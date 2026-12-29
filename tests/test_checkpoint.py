from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from nano_hafez.models.gpt import GPT
from nano_hafez.training import load_checkpoint, save_checkpoint


def _make_model_and_optimizer(make_gpt_config, seed=0, lr=1e-3):
    torch.manual_seed(seed)
    config = make_gpt_config(vocab_size=8, block_size=4, n_layers=1)
    model = GPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    return model, optimizer


def _populate_optimizer_state(model, optimizer):
    inputs = torch.randint(0, model.config.vocab_size, (2, 4))
    targets = torch.randint(0, model.config.vocab_size, (2, 4))
    logits = model(inputs)
    loss = F.cross_entropy(
        logits.reshape(-1, model.config.vocab_size),
        targets.reshape(-1),
    )
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _assert_nested_equal(actual, expected):
    if torch.is_tensor(expected):
        assert torch.is_tensor(actual)
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, type(expected))
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            _assert_nested_equal(actual_item, expected_item)
    else:
        assert actual == expected


def test_save_checkpoint_writes_expected_payload_and_creates_parents(
    make_gpt_config, tmp_path
):
    model, optimizer = _make_model_and_optimizer(make_gpt_config)
    _populate_optimizer_state(model, optimizer)
    path = str(tmp_path / "nested" / "checkpoint.pt")

    save_checkpoint(path, model, optimizer, iteration=12, val_loss=1.25)

    checkpoint_path = Path(path)
    assert checkpoint_path.is_file()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    assert set(checkpoint) == {
        "model_state_dict",
        "optimizer_state_dict",
        "iteration",
        "val_loss",
    }
    assert checkpoint["iteration"] == 12
    assert checkpoint["val_loss"] == pytest.approx(1.25)
    assert checkpoint["model_state_dict"].keys() == model.state_dict().keys()
    for key, expected_tensor in model.state_dict().items():
        assert torch.equal(checkpoint["model_state_dict"][key], expected_tensor)
    assert checkpoint["optimizer_state_dict"].keys() == optimizer.state_dict().keys()


def test_load_checkpoint_restores_model_and_optimizer_state(make_gpt_config, tmp_path):
    original_model, original_optimizer = _make_model_and_optimizer(
        make_gpt_config, seed=1, lr=1e-3
    )
    _populate_optimizer_state(original_model, original_optimizer)
    expected_optimizer_state = deepcopy(original_optimizer.state_dict())
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, original_model, original_optimizer, iteration=7, val_loss=1.25)

    target_model, target_optimizer = _make_model_and_optimizer(
        make_gpt_config, seed=2, lr=0.5
    )
    assert any(
        not torch.equal(original_param, target_param)
        for original_param, target_param in zip(
            original_model.parameters(), target_model.parameters()
        )
    )

    iteration, val_loss = load_checkpoint(
        str(path), target_model, target_optimizer, "cpu"
    )

    assert iteration == 7
    assert val_loss == pytest.approx(1.25)
    for original_param, target_param in zip(
        original_model.parameters(), target_model.parameters()
    ):
        assert torch.equal(original_param, target_param)
    _assert_nested_equal(target_optimizer.state_dict(), expected_optimizer_state)
