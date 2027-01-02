import torch

from whisper.decoding import GreedyDecoder


def test_greedy_decoder_preserves_finished_scores():
    decoder = GreedyDecoder(temperature=0, eot=2)
    tokens = torch.tensor([[0, 2], [0, 1]])
    scores = torch.tensor([-1.0, -2.0])
    logits = torch.tensor([[float("-inf")] * 3, [0.0, 1.0, 2.0]])

    result, completed = decoder.update(tokens, logits, scores)

    assert completed
    assert result.tolist() == [[0, 2, 2], [0, 1, 2]]
    assert scores[0] == -1.0
    assert torch.allclose(scores[1], -2.0 + logits[1].log_softmax(dim=0)[2])
