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


@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("add_one", [False, True])
def test_plain_and_offset_input(rows, add_one):
    from flashinfer.triton.offset_rmsnorm import bi_rmsnorm

    x, residual, w1, w2 = _inputs(rows)
    x = x.view(1, rows, H)
    residual = residual.view_as(x)
    out = bi_rmsnorm(x, w1, EPS, add_one=add_one)
    ref = x.double()
    scale = (ref.square().mean(-1, keepdim=True) + EPS).rsqrt()
    want = ref * scale * (w1.double() + float(add_one))
    torch.testing.assert_close(out.double(), want, rtol=2**-7, atol=1e-6)
    with_residual = bi_rmsnorm(x, w1, EPS, add_one=add_one, post_add=residual)
    assert torch.equal(with_residual, out + residual)
    if add_one:
        # Use a distinct epsilon and compute the second reference from the
        # actual BF16 residual to isolate errors in its reduction.
        y, nxt = bi_rmsnorm(
            x, w1, EPS, add_one=True, post_add=residual, next_offset=(w2, 1.0)
        )
        assert torch.equal(y, with_residual)
        y = y.double()
        want = y * (y.square().mean(-1, keepdim=True) + 1.0).rsqrt() * (1 + w2.double())
        torch.testing.assert_close(nxt.double(), want, rtol=2**-7, atol=1e-6)


def test_invalid_arguments_rejected_before_launch():
    from flashinfer.triton.offset_rmsnorm import bi_rmsnorm

    x, residual, w1, w2 = _inputs(2)
    for data in (x[:, :0], x[:, :-1], x[0, 0], x.t().contiguous().t()):
        with pytest.raises(ValueError):
            bi_rmsnorm(data, w1, EPS, add_one=True)
    for w in (w1.cpu(), w1[:-1], w1[None]):
        with pytest.raises(ValueError, match="weight"):
            bi_rmsnorm(x, w, EPS, add_one=False)
    for eps in (float("nan"), float("inf"), -EPS, 1e40):
        with pytest.raises(ValueError, match="epsilon"):
            bi_rmsnorm(x, w1, eps, add_one=True)
        with pytest.raises(ValueError, match="epsilon"):
            bi_rmsnorm(
                x, w1, EPS, add_one=True, post_add=residual, next_offset=(w2, eps)
            )
    with pytest.raises(TypeError, match="bfloat16"):
        bi_rmsnorm(x.float(), w1, EPS, add_one=True)
    with pytest.raises(TypeError, match="bool"):
        bi_rmsnorm(x, w1, EPS, add_one=1)
    with pytest.raises(ValueError, match="next_offset"):
        bi_rmsnorm(x, w1, EPS, add_one=True, next_offset=(w2, EPS))
    with pytest.raises(ValueError, match="next_offset"):
        bi_rmsnorm(x, w1, EPS, add_one=False, post_add=residual, next_offset=(w2, EPS))
    with pytest.raises(ValueError, match="post_add"):
        bi_rmsnorm(x, w1, EPS, add_one=True, post_add=residual[1:])
    with pytest.raises(ValueError, match="next_weight"):
        bi_rmsnorm(
            x, w1, EPS, add_one=True, post_add=residual, next_offset=(w2[1:], EPS)
        )
