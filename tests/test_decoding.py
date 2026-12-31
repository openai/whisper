import torch

from whisper.decoding import PyTorchInference
from whisper.model import ModelDimensions, Whisper


def test_rearrange_kv_cache():
    dims = ModelDimensions(4, 8, 8, 2, 1, 16, 12, 8, 2, 2)
    model = Whisper(dims)
    inference = PyTorchInference(model, initial_token_length=1)
    block = model.decoder.blocks[0]
    cross = block.cross_attn.key
    cache = {
        key: (torch.arange(48.0).reshape(3, 2, 8) + i).requires_grad_()
        for i, key in enumerate(inference.kv_modules + [cross])
    }
    inference.kv_cache = cache.copy()

    inference.rearrange_kv_cache([0, 1, 2])
    assert all(inference.kv_cache[key] is value for key, value in cache.items())

    # Two surviving beams can come from the same parent.
    inference.rearrange_kv_cache([2, 0, 2])
    for key in inference.kv_modules:
        reordered = inference.kv_cache[key]
        assert torch.equal(reordered, cache[key][[2, 0, 2]])
        assert not reordered.requires_grad
    assert inference.kv_cache[cross] is cache[cross]
