# Batch-invariant FP4 and FP8 options for Muse Glimmer 1.5

This branch is FlashInfer v0.7.7 plus two small options on the batch-invariant matrix multiplies. SGLang and Miles use them to run Muse Glimmer 1.5 with online NVFP4 and MXFP8 without their own kernels. There is no PR for this work yet.

| Function with `batch_invariant=True` | Before | Now |
| --- | --- | --- |
| `mm_fp4` | One `alpha` for the whole batch | Also one FP32 `alpha` per row of `a`, so each token keeps its own NVFP4 scale |
| `mm_mxfp8` | BF16 or FP16 output | Also FP32 output, so a bias can be added before the only rounding |

A per-row `alpha` is applied after the same sum over K. Each row has the bits it would have alone with its own scalar `alpha`. A scalar `alpha` gives the same results as before.

The full Glimmer recipe, speed and accuracy are in the [SGLang branch](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md). The trainer is in the [Miles branch](https://github.com/bzhng-development/miles/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md).

## Example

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

## Install

Use the image `lmsysorg/sglang@sha256:04b1f2ec123df7d081be35d6bc333cc01bf75668b47d7fd5029cd20c7b9dd2d1` (Python 3.12.16, Torch 2.15.0+cu134, CUDA 13.4, CuTe DSL 4.8.0).

```bash
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/flashinfer.git
cd flashinfer
git checkout --detach 76d873c2f2f6e528a11679c5a1914b0a655d8a86
git submodule update --init --depth 1 3rdparty/cutlass 3rdparty/spdlog 3rdparty/cccl
# NO_PIP stops the build from calling uv inside uv, which waits on its own lock.
FLASHINFER_BUILD_NO_PIP=1 FLASHINFER_BUILD_VERSION=0.7.7 \
  uv pip install --python /opt/sglang/bin/python3 --no-deps --no-build-isolation .
```

## Tests

These need a Blackwell GPU. The files are independent and can run on separate GPUs.

```bash
python3 -m pytest -q tests/gemm/test_batch_invariant_mm_fp4.py
python3 -m pytest -q tests/gemm/test_batch_invariant_mm_mxfp8.py tests/gemm/test_batch_invariant_mxfp8_mxfp4.py
python3 -m pytest -q tests/gemm/test_batch_invariant_mm_bf16.py
```

The new per-token test passes in all 12 cases on B300. A full run of the four files is queued.

The new test `test_per_token_alpha_scales_each_row_like_its_scalar` covers five shapes in NVFP4 and MXFP4, every kernel placement, reversed rows and single rows.

## Limits

- Checked on B300 (SM103) only.
- Per-row `alpha` covers `mm_fp4` only.
