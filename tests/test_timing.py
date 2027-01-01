import numpy as np
import pytest
import scipy.ndimage
import torch

from whisper.timing import (
    WordTiming,
    dtw_cpu,
    dtw_cuda,
    median_filter,
    merge_punctuations,
)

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


def test_merge_punctuations_preserves_timing():
    alignment = [
        WordTiming(" (", [1], 0.0, 0.2, 0.5),
        WordTiming("hello", [2, 3], 0.2, 0.8, 0.9),
        WordTiming(",", [4], 0.8, 1.0, 0.1),
        WordTiming(" world", [5], 1.0, 1.5, 0.8),
    ]
    merge_punctuations(
        alignment,
        prepended="\"'“¿([{-",
        appended="\"'.。,，!！?？:：”)]}、",
    )
    merged = [timing for timing in alignment if timing.word]
    assert [timing.word for timing in merged] == [" (hello,", " world"]
    # The merged word spans the punctuation tokens too, and its probability
    # is the token-weighted mean, matching find_alignment.
    assert merged[0].tokens == [1, 2, 3, 4]
    assert (merged[0].start, merged[0].end) == (0.0, 1.0)
    assert merged[0].probability == pytest.approx((0.5 + 0.9 * 2 + 0.1) / 4)


def test_merge_punctuations_prepended_mark_not_also_appended():
    alignment = [
        WordTiming(" A", [317], 0.0, 0.4, 0.9),
        WordTiming(" -", [532], 0.4, 0.6, 0.6),
        WordTiming(" B", [347], 0.6, 1.0, 0.8),
    ]
    merge_punctuations(alignment, prepended="-", appended=",")
    merged = [timing for timing in alignment if timing.word]
    # The mark belongs to " B" only; " A" must not absorb its end time.
    assert [(t.word, t.start, t.end) for t in merged] == [
        (" A", 0.0, 0.4),
        (" - B", 0.4, 1.0),
    ]
    assert merged[1].probability == pytest.approx(0.7)
