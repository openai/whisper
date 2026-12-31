from types import SimpleNamespace

import numpy as np
import pytest
import scipy.ndimage
import torch

from whisper.model import ModelDimensions, Whisper
from whisper.timing import dtw_cpu, dtw_cuda, find_alignment, median_filter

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


def test_alignment_uses_only_selected_layers(monkeypatch):
    model = Whisper(ModelDimensions(4, 16, 8, 2, 1, 20, 12, 8, 2, 3)).eval()
    model.decoder.positional_embedding.data.zero_()
    model.alignment_heads = torch.tensor(
        [[True, False], [False, False], [True, True]]
    ).to_sparse()
    tokenizer = SimpleNamespace(
        sot_sequence=[1],
        no_timestamps=2,
        eot=19,
        split_to_word_tokens=lambda tokens: (["a", "b", ""], [[3], [4], [19]]),
    )

    def unexpected_hook(*args, **kwargs):
        pytest.fail("cross-attention layer 1 contributes no alignment heads")

    monkeypatch.setattr(
        model.decoder.blocks[1].cross_attn, "register_forward_hook", unexpected_hook
    )
    words = find_alignment(model, tokenizer, [3, 4], torch.randn(4, 32), 24)
    assert [word.tokens for word in words] == [[3], [4]]
    assert all(0 <= word.start <= word.end < 12 / 50 for word in words)
    assert all(0.0 <= word.probability <= 1.0 for word in words)
