# FlashInfer: per-token NVFP4 `alpha`, FP32 MXFP8 output and a fused RMSNorm, all batch invariant

FlashInfer v0.7.8.post1 plus two options on the `batch_invariant=True` GEMMs and one RMSNorm kernel. SGLang and Miles use the GEMMs to run Muse Glimmer 1.5 in NVFP4 and MXFP8 with zero KL. SGLang uses the RMSNorm in every decoder layer. There is no PR for this work yet.

## API changes

| Function | v0.7.8.post1 | This branch |
| --- | --- | --- |
| `mm_fp4(..., batch_invariant=True)` | Scalar `alpha` | Scalar `alpha`, or a contiguous FP32 tensor of shape `(M,)` with one value per row of `a` |
| `mm_mxfp8(..., batch_invariant=True)` | `out_dtype` BF16 or FP16 | Also FP32 |
| `flashinfer.triton.offset_rmsnorm.bi_rmsnorm` | Not available | Post-norm, residual add and next pre-norm in one launch |

- **Per-token `alpha`:** NVFP4 activations with one global scale per token need one descale factor per row. Sharing a scalar across the batch would let one request change the rounding of another. The kernel computes `y[m, n] = round(alpha[m] * sum_k(a[m, k] * b[k, n]))`: one FP32 fold over K, one multiply, one rounding. Row `m` has the same bits as a call with only that row and its scalar `alpha`.
- **FP32 output:** returns the FP32 sum before rounding, so a caller can add a bias and round to BF16 once.
- **Fused RMSNorm:** for norms with a zero-centered gain, `y = x * rsqrt(mean(x^2) + eps) * (1 + w)`. Each row is one block, and the FP32 sum of squares is folded in fixed 1,024-column segments, the same order as Transformer Engine's RMSNorm in the trainer. `gemma_rmsnorm` followed by `gemma_fused_add_rmsnorm` is also batch invariant but needs two launches. On B300 the fused call takes 16 to 17 µs against 18 to 19 µs for up to 512 rows, and 86 against 105 µs for 8,192 rows. The file also holds the combined gather and norm that SGLang uses at TP 2.
- **Existing calls:** a scalar `alpha` and BF16 or FP16 output give the same bits as before.

Recipes, KL, speed and accuracy are in the [SGLang branch](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md). The trainer is in the [Miles branch](https://github.com/bzhng-development/miles/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md).

## Example

Each row of a batch matches the same row computed alone:

```python
import torch
from flashinfer import mm_fp4, nvfp4_quantize

x = torch.randn(8, 4096, dtype=torch.bfloat16, device="cuda")
w = torch.randn(2048, 4096, dtype=torch.bfloat16, device="cuda")
largest = 448.0 * 6.0

w_scale = largest / w.abs().amax().float().reshape(1)
w_codes, w_blocks = nvfp4_quantize(w, w_scale, batch_invariant=True)
x_codes, x_blocks, x_alpha = nvfp4_quantize(
    x, 1.0 / largest, per_token_activation=True, batch_invariant=True
)

def multiply(rows):
    codes, blocks, alpha = nvfp4_quantize(
        x[rows].contiguous(), 1.0 / largest, per_token_activation=True, batch_invariant=True
    )
    return mm_fp4(codes, w_codes.t(), blocks, w_blocks, alpha=alpha / w_scale, batch_invariant=True)

full = multiply(slice(None))
assert all(torch.equal(multiply(slice(i, i + 1)), full[i : i + 1]) for i in range(8))
```

## Environment

| Component | Version |
| --- | --- |
| Docker image | `lmsysorg/sglang-nightly:nightly-dev-20261231-53c6433b` |
| Image digest | `sha256:2ff0c969ca34577928e75e619ce97f2401ce2e5afe9620e487d8989375a6d785` |
| FlashInfer | `012a6d6145c2f8a7403769801854f2a92c8751f1`, based on v0.7.8.post1 |
| Runtime | Python 3.12.16, Torch 2.15.0+cu134, CUDA 13.4, CuTe DSL 4.8.0 |

```bash
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/flashinfer.git
cd flashinfer
git checkout --detach 012a6d6145c2f8a7403769801854f2a92c8751f1
git submodule update --init --depth 1 3rdparty/cutlass 3rdparty/spdlog 3rdparty/cccl
# NO_PIP stops the build from calling uv inside uv, which waits on its own lock.
FLASHINFER_BUILD_NO_PIP=1 uv pip install --python /opt/sglang/bin/python3 --no-deps --no-build-isolation .
```

The image's precompiled kernels are for 0.7.8. FlashInfer ignores them after this install and compiles kernels on first use. Section 2 of the SGLang recipe installs the matching 0.7.8.post1 kernels.

## Tests

These need a Blackwell GPU. The files are independent and can run on separate GPUs.

```bash
python3 -m pytest -q tests/gemm/test_batch_invariant_mm_fp4.py
python3 -m pytest -q tests/gemm/test_batch_invariant_mm_mxfp8.py
python3 -m pytest -q tests/gemm/test_batch_invariant_mm_mxfp8_mxfp4.py
python3 -m pytest -q tests/gemm/test_batch_invariant_mm_bf16.py
python3 -m pytest -q tests/norm/test_offset_rmsnorm.py
```

The four GEMM files pass on B300 with FlashInfer 0.7.8.post1: 81 (NVFP4), 41 (MXFP8), 54 (MXFP8 mixed, 7 skipped) and 69 (BF16) tests. The RMSNorm file passes its 4 tests.

`test_per_token_alpha_scales_each_row_like_its_scalar` is new. It covers five shapes in NVFP4 and MXFP4, every kernel placement, reversed rows and single rows.

## Limits

- Tested on B300 (SM103) only.
- Per-token `alpha` is available in `mm_fp4` only.
- `bi_rmsnorm` takes BF16 input with 6,656 columns, on SM10x only.
- `mm_fp4` output stays BF16 or FP16.
