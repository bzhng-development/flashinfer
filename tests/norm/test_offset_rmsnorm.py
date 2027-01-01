import pytest
import torch

from flashinfer.utils import get_compute_capability

H, EPS = 6656, 1e-5


@pytest.fixture(autouse=True)
def _sm10x():
    if (
        not torch.cuda.is_available()
        or get_compute_capability(torch.device("cuda"))[0] != 10
    ):
        pytest.skip("needs SM10x")


def _inputs(rows):
    torch.manual_seed(rows)
    x, residual = (
        s * torch.randn(rows, H, device="cuda").bfloat16() for s in (1.0, 20.0)
    )
    w1, w2 = (0.1 * torch.randn(H, device="cuda").bfloat16() for _ in range(2))
    return x, residual, w1, w2


@pytest.mark.parametrize("rows", [1, 7, 512])
def test_fused_call_matches_separate_norms(rows):
    from flashinfer.triton.offset_rmsnorm import bi_rmsnorm

    x, residual, w1, w2 = _inputs(rows)
    out, normalized = bi_rmsnorm(
        x, w1, EPS, add_one=True, post_add=residual, next_offset=(w2, EPS)
    )
    separate = bi_rmsnorm(x, w1, EPS, add_one=True) + residual
    assert torch.equal(out, separate)
    assert torch.equal(normalized, bi_rmsnorm(separate, w2, EPS, add_one=True))
    full = x.double()
    want = (
        full * (full.square().mean(-1, keepdim=True) + EPS).rsqrt() * (1 + w1.double())
    )
    torch.testing.assert_close(
        bi_rmsnorm(x, w1, EPS, add_one=True).double(), want, rtol=2**-7, atol=1e-6
    )


def test_rows_do_not_depend_on_the_batch():
    from flashinfer.triton.offset_rmsnorm import bi_rmsnorm

    x, residual, w1, w2 = _inputs(65)

    def call(rows):
        return bi_rmsnorm(
            x[rows].contiguous(),
            w1,
            EPS,
            add_one=True,
            post_add=residual[rows].contiguous(),
            next_offset=(w2, EPS),
        )

    want = call(torch.arange(65))
    for rows in (torch.arange(64, -1, -1), torch.tensor([33]), torch.arange(20, 65)):
        for got, full in zip(call(rows), want, strict=True):
            assert torch.equal(got, full[rows.cuda()])
