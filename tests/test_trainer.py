import math

import pytest
import torch
from torch import nn

from nano_hafez.models.gpt import GPT
from nano_hafez.training import (
    TokenizedData,
    load_checkpoint,
    save_checkpoint,
    train_gpt,
)
from nano_hafez.training.trainer import LRScheduler, configure_optimizer


def _scheduler_config(**overrides):
    config = {
        "warmup_iters": 4,
        "lr": 1e-3,
        "lr_decay_iters": 10,
        "min_lr": 1e-4,
        "decay_lr": True,
    }
    config.update(overrides)
    return config


def _train_config(tmp_path, **overrides):
    config = {
        "max_iters": 2,
        "batch_size": 2,
        "weight_decay": 0.01,
        "lr": 1e-3,
        "betas": [0.9, 0.99],
        "grad_clip": 1.0,
        "decay_lr": True,
        "warmup_iters": 1,
        "lr_decay_iters": 5,
        "min_lr": 1e-4,
        "eval_interval": 1,
        "eval_iters": 2,
    }
    config.update(overrides)
    return config


def _output_config(tmp_path):
    return {
        "best_iter_checkpoint": str(tmp_path / "outputs" / "best.pt"),
        "last_iter_checkpoint": str(tmp_path / "outputs" / "last.pt"),
    }


class _ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.matrix = nn.Parameter(torch.randn(3, 2))
        self.vector = nn.Parameter(torch.randn(3))
        self.scalar = nn.Parameter(torch.randn(()))
        self.frozen_matrix = nn.Parameter(torch.randn(2, 2), requires_grad=False)


class _OnlyDecayModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, 2))


class _OnlyNoDecayModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(2))


def test_lr_scheduler_warms_up_linearly_and_hits_rate_boundaries():
    config = _scheduler_config()
    scheduler = LRScheduler(config)
    lr = config["lr"]
    min_lr = config["min_lr"]

    assert scheduler(0) == pytest.approx(lr * 1 / 5)
    assert scheduler(2) == pytest.approx(lr * 3 / 5)
    assert scheduler(3) == pytest.approx(lr * 4 / 5)
    assert scheduler(4) == pytest.approx(lr)
    assert scheduler(10) == pytest.approx(min_lr)
    assert scheduler(11) == pytest.approx(min_lr)


def test_lr_scheduler_uses_cosine_decay_between_warmup_and_min_lr():
    config = _scheduler_config()
    scheduler = LRScheduler(config)

    for iteration in (5, 6, 7, 8, 9):
        progress = (iteration - config["warmup_iters"]) / (
            config["lr_decay_iters"] - config["warmup_iters"]
        )
        coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))
        expected = config["min_lr"] + coefficient * (
            config["lr"] - config["min_lr"]
        )
        assert scheduler(iteration) == pytest.approx(expected)


def test_lr_scheduler_keeps_constant_rate_after_warmup_when_decay_is_disabled():
    config = _scheduler_config(decay_lr=False, lr_decay_iters=100)
    scheduler = LRScheduler(config)

    assert scheduler(0) == pytest.approx(config["lr"] / 5)
    assert scheduler(3) == pytest.approx(config["lr"] * 4 / 5)
    for iteration in (4, 5, 20, 99):
        assert scheduler(iteration) == pytest.approx(config["lr"])


def test_lr_scheduler_keeps_constant_rate_when_decay_disabled_without_decay_iters():
    config = _scheduler_config(decay_lr=False)
    config.pop("lr_decay_iters")
    scheduler = LRScheduler(config)

    assert scheduler(3) == pytest.approx(config["lr"] * 4 / 5)
    for iteration in (4, 5, 20, 1000):
        assert scheduler(iteration) == pytest.approx(config["lr"])


def test_lr_scheduler_keeps_constant_rate_past_decay_iters_when_decay_disabled():
    config = _scheduler_config(decay_lr=False, lr_decay_iters=10)
    scheduler = LRScheduler(config)

    for iteration in (10, 11, 50):
        assert scheduler(iteration) == pytest.approx(config["lr"])


def test_lr_scheduler_requires_decay_iters_when_decay_enabled():
    config = _scheduler_config()
    config.pop("lr_decay_iters")

    with pytest.raises(ValueError, match="lr_decay_iters"):
        LRScheduler(config)


def test_lr_scheduler_defaults_to_enabled_decay():
    config = _scheduler_config()
    config.pop("decay_lr")

    scheduler = LRScheduler(config)

    assert scheduler(5) < config["lr"]
    assert scheduler(10) == pytest.approx(config["min_lr"])


@pytest.mark.parametrize("min_lr", [-1e-4, 2e-3])
def test_lr_scheduler_rejects_invalid_min_lr(min_lr):
    with pytest.raises(ValueError, match="between 0 and lr"):
        LRScheduler(_scheduler_config(min_lr=min_lr))


@pytest.mark.parametrize("lr_decay_iters", [4, 3])
def test_lr_scheduler_rejects_decay_ending_before_warmup(lr_decay_iters):
    with pytest.raises(ValueError, match="greater than warmup_iters"):
        LRScheduler(_scheduler_config(lr_decay_iters=lr_decay_iters))


def test_configure_optimizer_separates_weight_decay_and_no_decay_parameters():
    model = _ToyModel()
    optimizer = configure_optimizer(
        model,
        {"weight_decay": 0.1, "lr": 0.01, "betas": [0.8, 0.95]},
    )

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.defaults["lr"] == pytest.approx(0.01)
    assert optimizer.defaults["betas"] == (0.8, 0.95)
    assert len(optimizer.param_groups) == 2

    groups = {group["weight_decay"]: group for group in optimizer.param_groups}
    assert set(groups) == {0.1, 0.0}
    assert groups[0.1]["params"] == [model.matrix]
    assert groups[0.0]["params"] == [model.vector, model.scalar]
    for group in optimizer.param_groups:
        assert group["lr"] == pytest.approx(0.01)
        assert tuple(group["betas"]) == (0.8, 0.95)

    optimized_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    assert id(model.frozen_matrix) not in optimized_ids
    assert optimized_ids == {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }


@pytest.mark.parametrize(
    ("model", "expected_weight_decay"),
    [
        (_OnlyDecayModel(), 0.1),
        (_OnlyNoDecayModel(), 0.0),
    ],
)
def test_configure_optimizer_omits_empty_parameter_groups(
    model, expected_weight_decay
):
    optimizer = configure_optimizer(
        model,
        {"weight_decay": 0.1, "lr": 0.01, "betas": (0.9, 0.99)},
    )

    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(
        expected_weight_decay
    )
    assert optimizer.param_groups[0]["params"] == list(model.parameters())


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_iters": 0},
        {"batch_size": 0},
        {"eval_interval": 0, "eval_iters": 0},
        {"weight_decay": -0.1},
        {"betas": [0.9]},
        {"betas": [0.9, 0.99, 0.999]},
        {"betas": [-0.1, 0.9]},
        {"betas": [0.9, 1.0]},
        {"grad_clip": -0.1},
    ],
)
def test_train_gpt_validates_config_before_training(tmp_path, overrides):
    config = _train_config(tmp_path, **overrides)

    with pytest.raises(AssertionError):
        train_gpt(None, None, config, None, None, "cpu")


def test_train_gpt_trains_evaluates_and_saves_checkpoints(
    make_tokenized_dataset, make_gpt_config, tmp_path
):
    data_config = make_tokenized_dataset(
        train_tokens=list(range(8)) * 16,
        validation_tokens=list(range(8)) * 8,
        vocab_size=8,
        dtype="uint16",
    )
    data = TokenizedData(data_config)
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
    initial_parameters = [parameter.detach().clone() for parameter in model.parameters()]
    config = _train_config(
        tmp_path,
        max_iters=3,
        batch_size=2,
        eval_interval=1,
        eval_iters=2,
        grad_clip=1.0,
    )
    output_config = _output_config(tmp_path)

    result = train_gpt(model, data, config, None, output_config, "cpu")

    assert set(result) == {"total_iters", "best_iter", "best_loss"}
    assert result["total_iters"] == 3
    assert isinstance(result["best_iter"], int)
    assert 0 <= result["best_iter"] < config["max_iters"]
    assert math.isfinite(result["best_loss"])
    assert any(
        not torch.equal(initial, parameter)
        for initial, parameter in zip(initial_parameters, model.parameters())
    )

    best_path = tmp_path / "outputs" / "best.pt"
    last_path = tmp_path / "outputs" / "last.pt"
    assert best_path.is_file()
    assert last_path.is_file()

    best_checkpoint = torch.load(best_path, map_location="cpu")
    assert best_checkpoint["iteration"] == result["best_iter"]
    assert best_checkpoint["val_loss"] == pytest.approx(result["best_loss"])
    assert best_checkpoint["model_state_dict"].keys() == model.state_dict().keys()

    last_checkpoint = torch.load(last_path, map_location="cpu")
    assert last_checkpoint["iteration"] == config["max_iters"] - 1
    assert math.isfinite(last_checkpoint["val_loss"])
    assert result["best_loss"] <= last_checkpoint["val_loss"]
    for key, parameter in model.state_dict().items():
        assert torch.equal(last_checkpoint["model_state_dict"][key], parameter)

    restored_model = GPT(model_config)
    restored_optimizer = configure_optimizer(restored_model, config)
    iteration, val_loss = load_checkpoint(
        best_path, restored_model, restored_optimizer, "cpu"
    )
    assert iteration == result["best_iter"]
    assert val_loss == pytest.approx(result["best_loss"])
    for key, saved_parameter in best_checkpoint["model_state_dict"].items():
        assert torch.equal(saved_parameter, restored_model.state_dict()[key])


def test_train_gpt_evaluates_final_iteration_without_grad_clip(
    make_tokenized_dataset, make_gpt_config, tmp_path
):
    data = TokenizedData(
        make_tokenized_dataset(
            train_tokens=list(range(8)) * 8,
            validation_tokens=list(range(8)) * 4,
            vocab_size=8,
            dtype="uint16",
        )
    )
    model = GPT(
        make_gpt_config(
            vocab_size=8,
            block_size=4,
            n_layers=1,
            n_embed=16,
            n_heads=2,
            head_size=8,
        )
    )
    config = _train_config(
        tmp_path,
        max_iters=2,
        batch_size=2,
        eval_interval=10,
        eval_iters=1,
    )
    config.pop("grad_clip")
    output_config = _output_config(tmp_path)

    result = train_gpt(model, data, config, None, output_config, "cpu")

    assert result["total_iters"] == 2
    assert math.isfinite(result["best_loss"])
    assert (tmp_path / "outputs" / "best.pt").is_file()
    assert (tmp_path / "outputs" / "last.pt").is_file()
    last_checkpoint = torch.load(tmp_path / "outputs" / "last.pt", map_location="cpu")
    assert last_checkpoint["iteration"] == 1
    assert math.isfinite(last_checkpoint["val_loss"])


def test_train_gpt_resume_loads_checkpoint_parameters(
    make_tokenized_dataset, make_gpt_config, tmp_path
):
    data = TokenizedData(
        make_tokenized_dataset(
            train_tokens=list(range(8)) * 8,
            validation_tokens=list(range(8)) * 4,
            vocab_size=8,
            dtype="uint16",
        )
    )
    model_config = make_gpt_config(
        vocab_size=8,
        block_size=4,
        n_layers=1,
        n_embed=16,
        n_heads=2,
        head_size=8,
    )
    config = _train_config(
        tmp_path,
        max_iters=1,
        batch_size=2,
        eval_interval=1,
        eval_iters=1,
        lr=0.0,
        min_lr=0.0,
        weight_decay=0.0,
        warmup_iters=0,
        lr_decay_iters=1,
    )

    torch.manual_seed(1)
    source_model = GPT(model_config)
    source_optimizer = configure_optimizer(source_model, config)
    resume_path = tmp_path / "resume" / "checkpoint.pt"
    save_checkpoint(resume_path, source_model, source_optimizer, iteration=4, val_loss=2.5)

    torch.manual_seed(2)
    target_model = GPT(model_config)
    assert any(
        not torch.equal(source_parameter, target_parameter)
        for source_parameter, target_parameter in zip(
            source_model.parameters(), target_model.parameters()
        )
    )
    output_config = _output_config(tmp_path)

    result = train_gpt(target_model, data, config, str(resume_path), output_config, "cpu")

    for source_parameter, target_parameter in zip(
        source_model.parameters(), target_model.parameters()
    ):
        assert torch.equal(source_parameter, target_parameter)
    assert result["best_loss"] <= 2.5
    assert math.isfinite(result["best_loss"])
    last_checkpoint = torch.load(tmp_path / "outputs" / "last.pt", map_location="cpu")
    assert last_checkpoint["iteration"] == 0
    assert math.isfinite(last_checkpoint["val_loss"])
