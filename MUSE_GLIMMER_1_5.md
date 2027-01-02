# FlashInfer with per-token NVFP4 `alpha`, FP32 MXFP8 output and a fused RMSNorm, all batch invariant

This branch extends the batch-invariant GEMMs in FlashInfer v0.7.8.post1 and adds a fused normalization kernel. Glimmer uses the same forward kernels in serving and replay. See the [numerical checks](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md#independent-numerical-checks) for the scope of the measurements.

**Earlier W4A16 comparison.** Job 10117 compared the old weight packer with FlashInfer using synthetic data. At K=6,656 and N=202,112, 14 rounded weights differed. Eleven outputs differed at M=300. The other 19 output cases matched. The program logged the counts and exited successfully. A claim of equal bits at every shape was incorrect. These comparisons used the older kernels and a padded width. They provide no measure of task accuracy.

## API changes

| Function | v0.7.8.post1 | This branch |
| --- | --- | --- |
| `mm_fp4(..., batch_invariant=True)` | Scalar `alpha` | Scalar `alpha`, or a contiguous FP32 tensor of shape `(M,)` with one value per row of `a` |
| `mm_mxfp8(..., batch_invariant=True)` | `out_dtype` BF16 or FP16 | Also FP32 |
| `flashinfer.triton.offset_rmsnorm.bi_rmsnorm` | Not available | Post-norm, residual add and next pre-norm in one launch |

- **Per-token `alpha`.** NVFP4 activations with one global scale per token need one descale factor per row. Sharing a scalar across the batch would let one request change the rounding of another. The kernel computes `y[m, n] = round(alpha[m] * sum_k(a[m, k] * b[k, n]))`: one FP32 fold over K, one multiply, one rounding. Row `m` has the same bits as a call with only that row and its scalar `alpha`.
- **FP32 output.** The kernel returns the FP32 sum before rounding, so a caller can add a bias and round to BF16 once.
- **Fused RMSNorm.** For norms with a zero-centered gain, `y = x * rsqrt(mean(x^2) + eps) * (1 + w)`. Each row is one block, and the FP32 sum of squares is folded in fixed 1,024-column segments, the same order as Transformer Engine's RMSNorm in the trainer. `gemma_rmsnorm` followed by `gemma_fused_add_rmsnorm` is also batch invariant but needs two launches. On B300 the fused call takes 16 to 17 µs against 18 to 19 µs for up to 512 rows, and 86 against 105 µs for 8,192 rows. The file also holds the combined gather and norm that SGLang uses at TP 2.
- **Compatibility.** The MXFP8 operand-preparation helper retains the `out_dtypes` argument. The new output option is limited to the supported batch-invariant path. Malformed per-token scales and unsupported normalization shapes raise an exception even with assertions disabled.

Recipes, KL, speed and accuracy are in the [SGLang branch](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md). The trainer is in the [Miles branch](https://github.com/bzhng-development/miles/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md).

## Environment

| Component | Version |
| --- | --- |
| Docker image | `lmsysorg/sglang-nightly:nightly-dev-20261231-53c6433b` |
| Image digest | `sha256:2ff0c969ca34577928e75e619ce97f2401ce2e5afe9620e487d8989375a6d785` |
| FlashInfer | `220e7eb0f7d0028c137c200906c494b9736fff24`, based on v0.7.8.post1 |
| Runtime | Python 3.12.16, Torch 2.15.0+cu134, CUDA 13.4, CuTe DSL 4.8.0 |

Use a fresh directory in the serving image on a B300. Run this in the same shell as the example and tests. The build is installed under the reproduction directory. If you have already run the [SGLang setup](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md), reuse that directory and skip the clone and install. The precompiled kernels must match the installed Python package.

```bash setup
set -euo pipefail
export REPRO=${REPRO:-/repro}
export P=/opt/sglang/bin/python3
mkdir -p "$REPRO"
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/flashinfer.git "$REPRO/flashinfer"
git -C "$REPRO/flashinfer" checkout --detach 220e7eb0f7d0028c137c200906c494b9736fff24
git -C "$REPRO/flashinfer" submodule update --init --depth 1 3rdparty/cutlass 3rdparty/spdlog 3rdparty/cccl
(cd "$REPRO/flashinfer" && FLASHINFER_BUILD_NO_PIP=1 \
  uv pip install --python "$P" --target "$REPRO/flashinfer-site" --no-deps --no-build-isolation .)
uv pip uninstall --python "$P" flashinfer-cubin flashinfer-jit-cache flashinfer-jit-cache-sm{80,89,90a,100a,103a,107a,120f}
uv pip install --python "$P" --no-deps --index-url https://flashinfer.ai/whl flashinfer-cubin==0.7.8.post1
uv pip install --python "$P" --no-deps --index-url https://flashinfer.ai/whl/cu134 \
  flashinfer-jit-cache==0.7.8.post1+cu134 flashinfer-jit-cache-sm103a==0.7.8.post1+cu134
```

## Example

Compare an eight-row BF16 input projected through NVFP4 to eight independent single-row calls. The program checks the loaded package, output shape, dtype, finite values and every output bit. Expect `EXAMPLE_OK` only after all eight comparisons pass.

```bash example
set -euo pipefail
export REPRO=${REPRO:-/repro}
export P=/opt/sglang/bin/python3
cd "$REPRO"
export PYTHONPATH="$REPRO/flashinfer-site"
"$P" - <<'PY'
import os
from pathlib import Path

import flashinfer
import torch
from flashinfer import mm_fp4, nvfp4_quantize

installed = Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]) / "flashinfer"
revision = "220e7eb0f7d0028c137c200906c494b9736fff24"
if Path(flashinfer.__file__).resolve().parent != installed.resolve() or flashinfer.__git_commit__ != revision:
    raise RuntimeError("The example needs the pinned FlashInfer build")
print("FLASHINFER", revision)

torch.manual_seed(0)
x = torch.randn(8, 4096, dtype=torch.bfloat16, device="cuda")
w = torch.randn(2048, 4096, dtype=torch.bfloat16, device="cuda")
largest = 448.0 * 6.0
w_scale = largest / w.abs().amax().float().reshape(1)
w_codes, w_blocks = nvfp4_quantize(w, w_scale, batch_invariant=True)


def multiply(rows):
    codes, blocks, alpha = nvfp4_quantize(
        x[rows].contiguous(), 1.0 / largest, per_token_activation=True, batch_invariant=True
    )
    return mm_fp4(codes, w_codes.t(), blocks, w_blocks, alpha=alpha / w_scale, batch_invariant=True)


full = multiply(slice(None))
if full.shape != (8, 2048) or full.dtype != torch.bfloat16 or not torch.isfinite(full).all():
    raise RuntimeError("Invalid output")
if not torch.count_nonzero(full).item():
    raise RuntimeError("Empty signal")
for i in range(8):
    solo = multiply(slice(i, i + 1))
    if solo.dtype != full.dtype or not torch.equal(solo.view(torch.int16), full[i:i + 1].view(torch.int16)):
        raise RuntimeError(f"Different bits at row {i}")
print("EXAMPLE_OK")
PY
```

## Tests

Run the tests outside the source checkout so the installed package takes precedence. The checkout supplies the test helpers. The two invocations use the same test files as the device checks. Standard pytest collection on SM103 skips one SM107-only test and six optional exhaustive configurations. Inspect each skip reason before relying on the totals.

```bash test
set -euo pipefail
export REPRO=${REPRO:-/repro}
export P=/opt/sglang/bin/python3
cd "$REPRO"
export PYTHONPATH="$REPRO/flashinfer-site:$REPRO/flashinfer"
"$P" -m pytest -q -rs -p no:cacheprovider flashinfer/tests/norm/test_offset_rmsnorm.py \
    flashinfer/tests/gemm/test_batch_invariant_mm_{mxfp8,fp4}.py
"$P" -m pytest -q -rs -p no:cacheprovider flashinfer/tests/gemm/test_batch_invariant_mm_{bf16,mxfp8_mxfp4}.py
```

The targeted validation includes malformed scales, normalization shapes, dtypes, strides and compatibility with the earlier MXFP8 operand-preparation API. Job 10606 passed 134 tests in the first group on a B300. Job 10620 checked the eight-row example, then passed 69 BF16 and 54 mixed-format tests. Six optional exhaustive cases and one SM107-only case were skipped.

`test_per_token_alpha_scales_each_row_like_its_scalar` is new. It covers five shapes in NVFP4 and MXFP4, every kernel placement, reversed rows and single rows.

## Limits

- Tested on B300 (SM103) only.
- Per-token `alpha` is available in `mm_fp4` only.
- `bi_rmsnorm` takes BF16 input with 6,656 columns, on SM10x only.
- `mm_fp4` output stays BF16 or FP16.
