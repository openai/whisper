import numpy as np
import pytest
import scipy.ndimage
import torch

from whisper.timing import _alignment_median_filter, dtw_cpu, dtw_cuda, median_filter

sizes = [
    (10, 20),
    (32, 16),
    (123, 1500),
    (234, 189),
]
shapes = [
    (10,),
    (1, 15),
    (4, 5, 345),
    (6, 12, 240, 512),
]


@pytest.mark.parametrize("N, M", sizes)
def test_dtw(N: int, M: int):
    steps = np.concatenate([np.zeros(N - 1), np.ones(M - 1)])
    np.random.shuffle(steps)
    x = np.random.random((N, M)).astype(np.float32)

    i, j, k = 0, 0, 0
    trace = []
    while True:
        x[i, j] -= 1
        trace.append((i, j))

        if k == len(steps):
            break

        if k + 1 < len(steps) and steps[k] != steps[k + 1]:
            i += 1
            j += 1
            k += 2
            continue

        if steps[k] == 0:
            i += 1
        if steps[k] == 1:
            j += 1
        k += 1

    trace = np.array(trace).T
    dtw_trace = dtw_cpu(x)

    assert np.allclose(trace, dtw_trace)


@pytest.mark.requires_cuda
@pytest.mark.parametrize("N, M", sizes)
def test_dtw_cuda_equivalence(N: int, M: int):
    x_numpy = np.random.randn(N, M).astype(np.float32)
    x_cuda = torch.from_numpy(x_numpy).cuda()

    trace_cpu = dtw_cpu(x_numpy)
    trace_cuda = dtw_cuda(x_cuda)

    assert np.allclose(trace_cpu, trace_cuda)


@pytest.mark.parametrize("shape", shapes)
def test_median_filter(shape):
    x = torch.randn(*shape)

    for filter_width in [3, 5, 7, 13]:
        filtered = median_filter(x, filter_width)

        # using np.pad to reflect-pad, because Scipy's behavior is different near the edges.
        pad_width = filter_width // 2
        padded_x = np.pad(
            x, [(0, 0)] * (x.ndim - 1) + [(pad_width, pad_width)], mode="reflect"
        )
        scipy_filtered = scipy.ndimage.median_filter(
            padded_x, [1] * (x.ndim - 1) + [filter_width]
        )
        scipy_filtered = scipy_filtered[..., pad_width:-pad_width]

        assert np.allclose(filtered, scipy_filtered)


@pytest.mark.requires_cuda
@pytest.mark.parametrize("shape", shapes)
def test_median_filter_equivalence(shape):
    x = torch.randn(*shape)

    for filter_width in [3, 5, 7, 13]:
        filtered_cpu = median_filter(x, filter_width)
        filtered_gpu = median_filter(x.cuda(), filter_width).cpu()

        assert np.allclose(filtered_cpu, filtered_gpu)


def _alignment_with_valid_std(x, filter_width):
    std = torch.ones((x.shape[0], 1, x.shape[-1]), dtype=x.dtype)
    return _alignment_median_filter(x, filter_width, std)


def _sort_median_filter(x, filter_width):
    pad_width = filter_width // 2
    if x.shape[-1] <= pad_width:
        return x
    ndim = x.ndim
    if ndim <= 2:
        x = x[None, None, :]
    x = torch.nn.functional.pad(x, (pad_width, pad_width, 0, 0), mode="reflect")
    result = x.unfold(-1, filter_width, 1).sort()[0][..., pad_width]
    return result[0, 0] if ndim <= 2 else result


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_median_filter_cpu_selection_network(dtype, monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    # Exercise every overlapping view, repeated values, and reflection edges.
    x = (torch.arange(8 * 8 * 512, dtype=dtype) % 17 - 8).reshape(8, 8, 512)
    expected = _sort_median_filter(x, 7)
    actual = _alignment_with_valid_std(x, 7)
    assert torch.equal(actual, expected)
    assert actual.dtype == x.dtype
    assert actual.shape == x.shape

    # The original sort is retained independently for signed zeros and NaNs;
    # infinities are also checked in the selection network itself.
    int_dtype = torch.int32 if dtype == torch.float32 else torch.int64
    infinity = x.clone()
    infinity[..., 15] = float("inf")
    infinity[..., 16] = float("-inf")
    signed_zero = x.clone()
    signed_zero[..., 12:19] = torch.tensor(
        [0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0], dtype=dtype
    )
    nan = x.clone()
    nan[..., 13:17] = float("nan")
    for variant in (infinity, signed_zero, nan):
        for width in (3, 7, 13):
            assert torch.equal(
                _alignment_with_valid_std(variant, width).contiguous().view(int_dtype),
                _sort_median_filter(variant, width).contiguous().view(int_dtype),
            )

def test_median_filter_cpu_selection_network_gradient():
    x = torch.randn(4, 5, 512, requires_grad=True)
    reference = x.detach().clone().requires_grad_(True)
    _alignment_with_valid_std(x, 7).sum().backward()
    _sort_median_filter(reference, 7).sum().backward()
    assert torch.equal(x.grad, reference.grad)


def test_alignment_median_filter_fallback_shapes(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    for x in (
        torch.randn(4, 5, 3),
        torch.randn(4, 5, 345),
        torch.randn(8, 8, 512).transpose(0, 1),
    ):
        for width in (5, 7, 13):
            assert torch.equal(
                _alignment_with_valid_std(x, width), median_filter(x, width)
            )


def test_alignment_median_filter_all_binary_windows(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    # The zero-one principle checks every ordering pattern of seven values.
    patterns = ((torch.arange(128)[:, None] >> torch.arange(7)) & 1).float()
    x = patterns.unsqueeze(0).expand(32, -1, -1)
    assert torch.equal(_alignment_with_valid_std(x, 7), median_filter(x, 7))


def test_alignment_median_filter_invalid_std(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    # Reproduce a real zero-variance normalization, including original NaN bits.
    raw = torch.randn(8, 1, 550).expand(-1, 25, -1).softmax(-1)
    std, mean = torch.std_mean(raw, dim=-2, keepdim=True, unbiased=False)
    x = (raw - mean) / std
    assert torch.isnan(x).any()
    expected = median_filter(x, 7).contiguous().view(torch.int32)
    for stdev in (
        std, torch.full_like(std, float("nan")), torch.full_like(std, float("inf")),
        torch.ones_like(std),
    ):
        actual = _alignment_median_filter(x, 7, stdev)
        assert torch.equal(actual.contiguous().view(torch.int32), expected)


def test_alignment_median_filter_signed_zero_rows(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    x = torch.randn(8, 25, 550, generator=torch.Generator().manual_seed(8))
    cases = [x.clone(), x.clone(), torch.full_like(x, -0.0)]
    cases[0][0, 0, 0] = -0.0
    cases[1][..., ::3] = -0.0
    for variant in cases:
        expected = median_filter(variant, 7).contiguous().view(torch.int32)
        actual = _alignment_with_valid_std(variant, 7).contiguous().view(torch.int32)
        assert torch.equal(actual, expected)


def test_alignment_median_filter_small_parallel_fallback(monkeypatch):
    import whisper.timing as timing

    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)

    def unexpected_network(*args):
        raise AssertionError("small parallel alignment should keep the original sort")

    monkeypatch.setattr(timing, "_median7_cpu", unexpected_network)
    x = torch.randn(8, 25, 550)
    assert torch.equal(_alignment_with_valid_std(x, 7), median_filter(x, 7))


def test_alignment_median_filter_nonfinite_logits(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    logits = torch.randn(8, 25, 550, generator=torch.Generator().manual_seed(9))
    variants = [logits.clone() for _ in range(4)]
    variants[0][0, 0, 0] = float("-inf")
    variants[1][0, 0, 0] = float("inf")
    variants[2][0, 0, 0] = float("nan")
    variants[3][0, 0, :] = float("-inf")
    for i, variant in enumerate(variants):
        weights = variant.softmax(dim=-1)
        std, mean = torch.std_mean(weights, dim=-2, keepdim=True, unbiased=False)
        x = (weights - mean) / std
        if i == 0:
            assert torch.isfinite(std).all() and (std > 0).all()
            assert not torch.isnan(x).any()
        else:
            assert not torch.isfinite(std).all()
        actual = _alignment_median_filter(x, 7, std).contiguous().view(torch.int32)
        expected = median_filter(x, 7).contiguous().view(torch.int32)
        assert torch.equal(actual, expected)
