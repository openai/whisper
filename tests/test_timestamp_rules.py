from types import SimpleNamespace

import torch

from whisper.decoding import ApplyTimestampRules

# Two text tokens, EOT, no-timestamps, and three timestamps.
tokenizer = SimpleNamespace(eot=2, no_timestamps=3, timestamp_begin=4)


def test_initial_timestamp_limit_ignores_prompt():
    rules = ApplyTimestampRules(
        tokenizer, sample_begin=2, max_initial_timestamp_index=1
    )
    logits = torch.zeros(1, 7)
    rules.apply(logits, torch.tensor([[6, 0]]))
    assert torch.isfinite(logits[0]).nonzero().flatten().tolist() == [4, 5]


def test_first_sampled_timestamp_requires_text_even_after_a_text_prompt():
    rules = ApplyTimestampRules(
        tokenizer, sample_begin=1, max_initial_timestamp_index=None
    )
    logits = torch.zeros(1, 7)
    rules.apply(logits, torch.tensor([[0, 4]]))
    assert torch.isfinite(logits[0]).nonzero().flatten().tolist() == [0, 1, 2]


def test_timestamp_rules_are_independent_across_beams():
    rules = ApplyTimestampRules(
        tokenizer, sample_begin=1, max_initial_timestamp_index=None
    )
    tokens = torch.tensor(
        [
            [6, 4, 0, 1, 1],  # text is more likely
            [6, 4, 0, 1, 1],  # combined timestamp probability wins
            [6, 4, 0, 1, 5],  # end of a segment
            [6, 4, 0, 5, 5],  # start of the next segment
            [6, 5, 0, 1, 1],  # a tie leaves text available
        ]
    )
    logits = torch.zeros(len(tokens), 7)
    logits[0, 0] = 2
    logits[1, 0] = 0.5
    logits[2, tokenizer.eot] = 2
    rules.apply(logits, tokens)

    assert [row.nonzero().flatten().tolist() for row in torch.isfinite(logits)] == [
        [0, 1, 2, 5, 6],
        [5, 6],
        [2, 5, 6],
        [0, 1, 2],
        [0, 1, 2, 6],
    ]
