"""Batch-invariant RMSNorm for one BF16 row per block, with the FP32 reduction tree of Transformer Engine.

One launch covers the post-norm, the residual add and the next pre-norm of a decoder layer, which
``flashinfer.norm.gemma_rmsnorm`` and ``gemma_fused_add_rmsnorm`` need two launches for.
"""

import math

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _inverse_rms(x, segment, n, eps):
    partial = gl.sum(x * x, axis=1)
    acc = 0.0
    for i in gl.static_range(7):
        acc += gl.sum(gl.where(segment == i, partial, 0.0))
    return gl.rsqrt(acc / n + eps)


@gluon.jit
def _bi_rmsnorm(
    X,
    W,
    Y,
    Residual,
    NextW,
    NextY,
    n,
    eps,
    next_eps,
    ADD_ONE: gl.constexpr,
    D: gl.constexpr,
):
    row = gl.program_id(0)
    # The four warps share the same 1024-column tree as FP32 mean_dim.
    # Reduce the seven segments together, then add their totals in order.
    # A single reduction over the entire row rounds differently.
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [1, 4], [1, 0])
    segment = gl.arange(0, 8, layout=gl.SliceLayout(1, layout))
    lane = gl.arange(0, 1024, layout=gl.SliceLayout(0, layout))
    col = segment[:, None] * 1024 + lane[None, :]
    idx = row * D + col
    x = gl.load(X + idx, mask=col < D, other=0.0).to(gl.float32)
    w = gl.load(W + col, mask=col < D, other=0.0).to(gl.float32)
    if NextW is not None:
        next_w = gl.load(NextW + col, mask=col < D, other=0.0).to(gl.float32)
    inv = _inverse_rms(x, segment, n, eps)
    if ADD_ONE:
        w += 1.0
    # Match the BF16 cast before the decoder adds its residual.
    y = (x * inv * w).to(gl.bfloat16)
    if Residual is not None:
        y += gl.load(Residual + idx, mask=col < D, other=0.0)
    gl.store(Y + idx, y, mask=col < D)
    if NextW is not None:
        # Keep the stored residual as the input for the next reduction.
        z = y.to(gl.float32)
        scale = _inverse_rms(z, segment, n, next_eps)
        gl.store(NextY + idx, z * scale * (1.0 + next_w), mask=col < D)


@gluon.jit
def _gather_pair_rmsnorm(
    X,
    Scratch,
    Multicast,
    Pads,
    W,
    Y,
    Residual,
    NextW,
    NextY,
    n,
    eps,
    next_eps,
    RANK: gl.constexpr,
    PAIR_OFFSET: gl.constexpr,
):
    row = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    # One CTA per token. Publish both 3328-column shards in 16-byte writes.
    off = gl.arange(0, 512, layout=layout) * 8
    src = X + row * 3328 + off
    dst = Multicast.to(gl.pointer_type(gl.bfloat16)) + row * 6656 + RANK * 3328 + off
    gl.inline_asm_elementwise(
        """
        {
            .reg .pred %p;
            .reg .b32 a, b, c, d;
            setp.lt.s32 %p, $3, 3328;
            @%p ld.global.v4.b32 {a, b, c, d}, [$1];
            @%p multimem.st.relaxed.sys.global.v4.f32 [$2], {a, b, c, d};
            mov.u32 $0, 0;
        }
        """,
        "=r,l,l,r",
        args=[src, dst, off],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )
    # The release follows all multicast writes by this CTA. Wait for the
    # matching row epoch before the local reduction reads the entire row.
    table = Pads.to(gl.pointer_type(gl.uint64))
    own = gl.load(table + RANK).to(gl.pointer_type(gl.uint32)) + PAIR_OFFSET + row * 2
    other = (
        gl.load(table + 1 - RANK).to(gl.pointer_type(gl.uint32)) + PAIR_OFFSET + row * 2
    )
    ready = gl.inline_asm_elementwise(
        """
        {
            .reg .u32 %tid0, %epoch, %seen;
            .reg .pred %p;
            bar.sync 0;
            mov.u32 %tid0, %tid.x;
            setp.ne.u32 %p, %tid0, 0;
            @%p bra wait_done;
            ld.global.u32 %epoch, [$1];
            add.u32 %epoch, %epoch, 1;
            st.global.u32 [$1], %epoch;
            st.release.sys.global.u32 [$2], %epoch;
            retry_epoch:
            ld.acquire.sys.global.u32 %seen, [$3];
            setp.ne.u32 %p, %seen, %epoch;
            @%p bra retry_epoch;
            wait_done:
            bar.sync 0;
            mov.u32 $0, 0;
        }
        """,
        "=r,l,l,l",
        args=[own + RANK, other + RANK, own + 1 - RANK],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )
    _bi_rmsnorm(
        Scratch + ready, W, Y, Residual, NextW, NextY, n, eps, next_eps, True, 6656
    )


def _check_input(name, tensor, shape, device):
    if tensor.dtype != torch.bfloat16:
        raise TypeError(f"{name} must be bfloat16")
    if tensor.shape != shape or not tensor.is_contiguous() or tensor.device != device:
        raise ValueError(f"{name} must be contiguous with shape {shape} on {device}")


def _check_eps(eps):
    if not isinstance(eps, (float, int)) or isinstance(eps, bool):
        raise TypeError("epsilon must be a real scalar")
    if not math.isfinite(eps) or not 0 <= eps <= torch.finfo(torch.float32).max:
        raise ValueError("epsilon must be nonnegative and finite in float32")
    return float(eps)


def bi_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    add_one: bool,
    post_add: torch.Tensor | None = None,
    next_offset: tuple[torch.Tensor, float] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Normalize contiguous BF16 rows of width 6656 on SM10x.

    With a following offset norm, return both the updated residual and the
    normalized input. All inputs share a device. Empty batches are valid.
    """
    if x.ndim == 0 or x.shape[-1] != 6656 or x.numel() >= 2**31:
        raise ValueError("expected rows of width 6656 with 32-bit indexing")
    if not isinstance(add_one, bool):
        raise TypeError("add_one must be a bool")
    _check_input("x", x, x.shape, x.device)
    _check_input("weight", weight, (6656,), x.device)
    eps = _check_eps(eps)
    if post_add is not None:
        _check_input("post_add", post_add, x.shape, x.device)
    next_weight, next_eps, normalized = None, 0.0, None
    if next_offset is not None:
        if post_add is None or not add_one:
            raise ValueError("next_offset requires post_add and add_one=True")
        next_weight, next_eps = next_offset
        _check_input("next_weight", next_weight, weight.shape, x.device)
        next_eps = _check_eps(next_eps)
    if not x.is_cuda or torch.cuda.get_device_capability(x.device)[0] != 10:
        raise ValueError("bi_rmsnorm requires an SM10x CUDA device")
    if next_offset is not None:
        normalized = torch.empty_like(x)
    out = torch.empty_like(x)
    rows = x.numel() // x.shape[-1]
    if rows:
        with torch.cuda.device(x.device):
            _bi_rmsnorm[(rows,)](
                x,
                weight,
                out,
                post_add,
                next_weight,
                normalized,
                x.shape[-1],
                eps,
                next_eps,
                add_one,
                x.shape[-1],
                num_warps=4,
                enable_fp_fusion=False,
            )
    return out if normalized is None else (out, normalized)
