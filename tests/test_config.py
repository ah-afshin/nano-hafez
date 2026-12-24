import pytest
import torch

from nano_hafez.models.config import GPTConfig
from nano_hafez.models.gpt import GPT

POSITIVE_FIELDS = [
    "n_embed",
    "n_heads",
    "block_size",
    "vocab_size",
    "head_size",
    "ff_hidden",
    "n_layers",
]

DROPOUT_FIELDS = [
    "ff_dropout",
    "embd_dropout",
    "attn_dropout",
    "residual_dropout",
]


def test_valid_config_preserves_values_and_optional_defaults(gpt_kwargs):
    required = {
        key: value
        for key, value in gpt_kwargs.items()
        if key not in {"negative_slope", "ln_eps"}
    }

    config = GPTConfig(**required)

    assert config.n_embed == required["n_embed"]
    assert config.block_size == required["block_size"]
    assert config.negative_slope is None
    assert config.ln_eps == 1e-5


def test_leaky_relu_accepts_negative_slope(make_gpt_config):
    config = make_gpt_config(mlp_activ_func="leaky_relu", negative_slope=0.01)

    assert config.mlp_activ_func == "leaky_relu"
    assert config.negative_slope == 0.01


@pytest.mark.parametrize("field", POSITIVE_FIELDS)
def test_non_positive_dimensions_are_rejected(gpt_kwargs, field):
    for value in (0, -1):
        with pytest.raises(ValueError, match=field):
            GPTConfig(**{**gpt_kwargs, field: value})


@pytest.mark.parametrize("field", DROPOUT_FIELDS)
@pytest.mark.parametrize("value", [-0.1, 1.0, 1.5])
def test_invalid_dropout_values_are_rejected(gpt_kwargs, field, value):
    with pytest.raises(ValueError, match=field):
        GPTConfig(**{**gpt_kwargs, field: value})


@pytest.mark.parametrize("field", DROPOUT_FIELDS)
@pytest.mark.parametrize("value", [0.0, 0.999])
def test_boundary_valid_dropout_values_are_accepted(gpt_kwargs, field, value):
    config = GPTConfig(**{**gpt_kwargs, field: value})

    assert getattr(config, field) == value


def test_leaky_relu_requires_negative_slope(gpt_kwargs):
    kwargs = {
        key: value
        for key, value in gpt_kwargs.items()
        if key != "negative_slope"
    }
    kwargs["mlp_activ_func"] = "leaky_relu"

    with pytest.raises(ValueError, match="negative_slope"):
        GPTConfig(**kwargs)


def test_unknown_activation_is_rejected_when_building_model(make_gpt_config):
    config = make_gpt_config(mlp_activ_func="unknown_activation")

    with pytest.raises(KeyError):
        GPT(config)


def test_unsupported_init_method_is_rejected_when_building_model(make_gpt_config):
    config = make_gpt_config(init_method="xavier")

    with pytest.raises(AssertionError):
        GPT(config)


def test_negative_init_std_is_rejected_during_initialization(make_gpt_config):
    config = make_gpt_config(init_std=-0.01)

    with pytest.raises(RuntimeError):
        GPT(config)


def test_zero_init_std_is_allowed_and_zeroes_learned_weights(make_gpt_config):
    config = make_gpt_config(init_std=0.0, tie_weights=False)

    model = GPT(config)

    assert torch.count_nonzero(model.token_embd.weight) == 0
    assert torch.count_nonzero(model.position_embd.weight) == 0
    assert torch.count_nonzero(model.head.weight) == 0


def test_projection_false_rejects_mismatched_head_dimensions(make_gpt_config):
    config = make_gpt_config(
        n_embed=16,
        n_heads=2,
        head_size=3,
        projection=False,
    )

    with pytest.raises(AssertionError):
        GPT(config)


def test_projection_true_allows_nonstandard_head_dimensions(make_gpt_config):
    config = make_gpt_config(
        n_embed=16,
        n_heads=2,
        head_size=3,
        projection=True,
    )

    model = GPT(config)

    projection = model.blocks[0].self_attention.project
    assert projection is not None
    assert projection.in_features == 6
    assert projection.out_features == 16
