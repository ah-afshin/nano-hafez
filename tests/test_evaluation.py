import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nano_hafez.models.gpt import GPT
from nano_hafez.training import TokenizedData
from nano_hafez.training.evaluation import estimate_loss


class _SpyData:
    def __init__(self):
        self.calls = []

    def get_batch(self, split, batch_size, block_size, device):
        self.calls.append((split, batch_size, block_size, device))
        inputs = torch.zeros((batch_size, block_size), dtype=torch.long)
        targets = torch.zeros_like(inputs)
        return inputs, targets


class _ZeroLogitModel(nn.Module):
    def __init__(self, vocab_size=5):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, inputs):
        return torch.zeros(
            (inputs.shape[0], inputs.shape[1], self.config.vocab_size),
            device=inputs.device,
        )


def test_estimate_loss_returns_finite_losses_for_both_splits(
    make_tokenized_dataset, make_gpt_config
):
    config = make_tokenized_dataset(
        train_tokens=(list(range(8)) * 8),
        validation_tokens=(list(range(8)) * 4),
        vocab_size=8,
        dtype="uint16",
    )
    data = TokenizedData(config)
    model_config = make_gpt_config(
        vocab_size=8,
        block_size=4,
        n_layers=1,
        n_embed=16,
        n_heads=2,
        head_size=8,
    )
    torch.manual_seed(0)
    model = GPT(model_config)
    model.eval()

    torch.manual_seed(42)
    with torch.no_grad():
        expected = {}
        for split in ("train", "validation"):
            losses = []
            for _ in range(3):
                inputs, targets = data.get_batch(split, 2, 4, "cpu")
                logits = model(inputs)
                loss = F.cross_entropy(logits.reshape(-1, 8), targets.reshape(-1))
                losses.append(loss.item())
            expected[split] = sum(losses) / len(losses)

    torch.manual_seed(42)
    model.train()
    results = estimate_loss(
        model,
        data,
        batch_size=2,
        block_size=4,
        eval_iters=3,
        device="cpu",
    )

    assert set(results) == {"train", "validation"}
    assert model.training is False
    for split in ("train", "validation"):
        assert isinstance(results[split], float)
        assert math.isfinite(results[split])
        assert results[split] == pytest.approx(expected[split], rel=1e-6, abs=1e-8)


def test_estimate_loss_evaluates_both_splits_with_requested_parameters():
    data = _SpyData()
    model = _ZeroLogitModel(vocab_size=5)

    result = estimate_loss(
        model,
        data,
        batch_size=3,
        block_size=2,
        eval_iters=4,
        device="cpu",
    )

    assert model.training is False
    assert data.calls == [("train", 3, 2, "cpu")] * 4 + [
        ("validation", 3, 2, "cpu")
    ] * 4
    assert result["train"] == pytest.approx(math.log(5))
    assert result["validation"] == pytest.approx(math.log(5))
