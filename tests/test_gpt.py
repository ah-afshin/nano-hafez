import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nano_hafez.models.gpt import (
    GPT,
    CausalSelfAttention,
    LayerNorm,
    MultiHeadAttention,
)


@pytest.fixture
def model_factory(make_gpt_config):
    def _make(seed=0, **overrides):
        torch.manual_seed(seed)
        return GPT(make_gpt_config(**overrides))

    return _make


@pytest.mark.parametrize(
    ("batch_size", "seq_len"),
    [(1, 1), (2, 3), (3, 5), (2, 8)],
)
def test_forward_logits_shape(model_factory, batch_size, seq_len):
    model = model_factory()
    model.eval()
    tokens = torch.randint(0, model.config.vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        logits = model(tokens)

    assert logits.shape == (batch_size, seq_len, model.config.vocab_size)
    assert torch.isfinite(logits).all()


def test_logits_last_dimension_uses_config_vocabulary_size(model_factory):
    model = model_factory(vocab_size=17)
    model.eval()
    tokens = torch.randint(0, model.config.vocab_size, (2, 4))

    with torch.no_grad():
        logits = model(tokens)

    assert logits.shape == (2, 4, 17)


def test_sequences_longer_than_block_size_are_rejected(model_factory):
    model = model_factory(block_size=6)
    model.eval()
    tokens = torch.randint(0, model.config.vocab_size, (1, 7))

    with pytest.raises(AssertionError):
        model(tokens)


def test_forward_backward_produces_finite_logits_loss_and_gradients(model_factory):
    model = model_factory(tie_weights=True)
    model.train()
    torch.manual_seed(123)
    tokens = torch.randint(
        0,
        model.config.vocab_size,
        (2, model.config.block_size),
    )
    targets = torch.randint(
        0,
        model.config.vocab_size,
        (2, model.config.block_size),
    )

    logits = model(tokens)
    assert torch.isfinite(logits).all()
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()

    named_parameters = list(model.named_parameters())
    assert named_parameters
    for name, parameter in named_parameters:
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


@pytest.mark.parametrize("cut", [1, 4])
def test_causal_mask_hides_future_tokens_in_eval_mode(model_factory, cut):
    model = model_factory(tie_weights=True)
    model.eval()
    torch.manual_seed(7)
    tokens = torch.randint(
        0,
        model.config.vocab_size,
        (2, model.config.block_size),
    )
    changed = tokens.clone()
    changed[:, cut:] = (changed[:, cut:] + 1) % model.config.vocab_size
    assert not torch.equal(tokens, changed)

    with torch.no_grad():
        original_logits = model(tokens)
        changed_logits = model(changed)

    assert torch.allclose(original_logits[:, :cut], changed_logits[:, :cut], rtol=0, atol=1e-6)
    assert not torch.allclose(
        original_logits[:, cut:],
        changed_logits[:, cut:],
        rtol=0,
        atol=1e-6,
    )


def test_causal_self_attention_output_dimension(make_gpt_config):
    config = make_gpt_config(attn_dropout=0.0)
    attention = CausalSelfAttention(config)
    attention.eval()
    inputs = torch.randn(2, 5, config.n_embed)

    with torch.no_grad():
        output = attention(inputs)

    assert output.shape == (2, 5, config.head_size)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize(
    ("projection", "head_size"),
    [(True, 6), (False, 8)],
)
def test_multi_head_attention_output_dimensions(
    make_gpt_config, projection, head_size
):
    config = make_gpt_config(
        projection=projection,
        head_size=head_size,
        residual_dropout=0.0,
    )
    attention = MultiHeadAttention(config)
    attention.eval()
    inputs = torch.randn(2, 5, config.n_embed)

    assert len(attention.heads) == config.n_heads
    if projection:
        assert isinstance(attention.project, nn.Linear)
        assert attention.project.in_features == config.head_size * config.n_heads
        assert attention.project.out_features == config.n_embed
    else:
        assert attention.project is None

    with torch.no_grad():
        output = attention(inputs)

    assert output.shape == (2, 5, config.n_embed)
    assert torch.isfinite(output).all()


def test_projection_disabled_gpt_still_runs_forward(model_factory):
    model = model_factory(
        projection=False,
        n_embed=16,
        n_heads=2,
        head_size=8,
    )
    model.eval()
    tokens = torch.randint(0, model.config.vocab_size, (2, 4))

    with torch.no_grad():
        logits = model(tokens)

    assert logits.shape == (2, 4, model.config.vocab_size)
    assert torch.isfinite(logits).all()


def test_weight_tying_shares_parameter_identity(model_factory):
    model = model_factory(tie_weights=True)

    assert model.head.weight is model.token_embd.weight
    assert model.head.weight.data_ptr() == model.token_embd.weight.data_ptr()


def test_untied_weights_are_independent_parameters(model_factory):
    model = model_factory(tie_weights=False)

    assert model.head.weight is not model.token_embd.weight
    assert model.head.weight.data_ptr() != model.token_embd.weight.data_ptr()
    assert model.head.weight.shape == (model.config.vocab_size, model.config.n_embed)
    assert model.token_embd.weight.shape == (
        model.config.vocab_size,
        model.config.n_embed,
    )

    with torch.no_grad():
        head_before = model.head.weight.clone()
        model.token_embd.weight.add_(1.0)
        assert torch.equal(model.head.weight, head_before)


def test_normal_init_uses_configured_std_and_zeroes_biases(model_factory):
    init_std = 0.04
    model = model_factory(
        n_embed=32,
        n_heads=4,
        head_size=8,
        block_size=8,
        vocab_size=64,
        ff_hidden=64,
        n_layers=4,
        tie_weights=False,
        init_method="normal",
        init_std=init_std,
        block_ln_bias=True,
        final_ln_bias=True,
        qkv_bias=True,
        proj_bias=True,
        mlp_bias=True,
        head_bias=True,
    )

    weights = [
        model.token_embd.weight,
        model.position_embd.weight,
        model.head.weight,
        model.blocks[0].feedforward.net[0].weight,
        model.blocks[0].feedforward.net[2].weight,
        model.blocks[0].self_attention.project.weight,
    ]
    for weight in weights:
        flat = weight.detach().flatten()
        assert abs(flat.mean().item()) < 0.01
        assert flat.std().item() == pytest.approx(init_std, rel=0.2)

    for name, parameter in model.named_parameters():
        if name.endswith("bias"):
            assert torch.count_nonzero(parameter) == 0, name


def test_nanogpt_init_rescales_residual_projections(model_factory):
    init_std = 0.04
    n_layers = 4
    model = model_factory(
        n_embed=32,
        n_heads=4,
        head_size=8,
        block_size=8,
        vocab_size=64,
        ff_hidden=64,
        n_layers=n_layers,
        tie_weights=False,
        init_method="nanogpt",
        init_std=init_std,
    )
    expected_residual_std = init_std / (2 * n_layers) ** 0.5

    attention_projections = torch.cat(
        [block.self_attention.project.weight.detach().flatten() for block in model.blocks]
    )
    mlp_output_projections = torch.cat(
        [block.feedforward.net[2].weight.detach().flatten() for block in model.blocks]
    )
    for weights in (attention_projections, mlp_output_projections):
        assert abs(weights.mean().item()) < 0.01
        assert weights.std().item() == pytest.approx(expected_residual_std, rel=0.2)

    other_linear_weights = torch.cat(
        [block.feedforward.net[0].weight.detach().flatten() for block in model.blocks]
    )
    assert other_linear_weights.std().item() == pytest.approx(init_std, rel=0.2)
    assert model.token_embd.weight.detach().std().item() == pytest.approx(
        init_std, rel=0.2
    )


def test_optional_biases_are_absent_when_disabled(model_factory):
    model = model_factory(
        tie_weights=False,
        block_ln_bias=False,
        final_ln_bias=False,
        qkv_bias=False,
        proj_bias=False,
        mlp_bias=False,
        head_bias=False,
    )
    block = model.blocks[0]

    assert block.layer_norm_1.bias is None
    assert block.layer_norm_2.bias is None
    assert model.layer_norm.bias is None
    for head in block.self_attention.heads:
        assert head.query.bias is None
        assert head.key.bias is None
        assert head.value.bias is None
    assert block.self_attention.project.bias is None
    assert block.feedforward.net[0].bias is None
    assert block.feedforward.net[2].bias is None
    assert model.head.bias is None


def test_optional_biases_are_created_with_expected_shapes_when_enabled(model_factory):
    model = model_factory(
        tie_weights=False,
        block_ln_bias=True,
        final_ln_bias=True,
        qkv_bias=True,
        proj_bias=True,
        mlp_bias=True,
        head_bias=True,
    )
    block = model.blocks[0]
    config = model.config

    assert block.layer_norm_1.bias is not None
    assert block.layer_norm_2.bias is not None
    assert block.layer_norm_1.bias.shape == (config.n_embed,)
    assert block.layer_norm_2.bias.shape == (config.n_embed,)
    assert model.layer_norm.bias is not None
    assert model.layer_norm.bias.shape == (config.n_embed,)

    for head in block.self_attention.heads:
        assert head.query.bias is not None
        assert head.key.bias is not None
        assert head.value.bias is not None
        assert head.query.bias.shape == (config.head_size,)
        assert head.key.bias.shape == (config.head_size,)
        assert head.value.bias.shape == (config.head_size,)

    assert block.self_attention.project.bias is not None
    assert block.self_attention.project.bias.shape == (config.n_embed,)
    assert block.feedforward.net[0].bias is not None
    assert block.feedforward.net[0].bias.shape == (config.ff_hidden,)
    assert block.feedforward.net[2].bias is not None
    assert block.feedforward.net[2].bias.shape == (config.n_embed,)
    assert model.head.bias is not None
    assert model.head.bias.shape == (config.vocab_size,)

    for name, parameter in model.named_parameters():
        if name.endswith("bias"):
            assert torch.count_nonzero(parameter) == 0, name


def test_layernorm_initialization_and_optional_bias():
    without_bias = LayerNorm(4, eps=1e-5, bias=False)
    assert without_bias.bias is None
    assert torch.equal(without_bias.weight, torch.ones(4))

    with_bias = LayerNorm(4, eps=1e-5, bias=True)
    assert with_bias.bias is not None
    assert torch.equal(with_bias.weight, torch.ones(4))
    assert torch.equal(with_bias.bias, torch.zeros(4))


@pytest.mark.parametrize(
    ("activation", "expected_type"),
    [
        ("relu", nn.ReLU),
        ("gelu", nn.GELU),
        ("silu", nn.SiLU),
        ("leaky_relu", nn.LeakyReLU),
    ],
)
def test_supported_activations_build_and_run(
    model_factory, activation, expected_type
):
    overrides = {"mlp_activ_func": activation}
    if activation == "leaky_relu":
        overrides["negative_slope"] = 0.01
    model = model_factory(**overrides)
    model.eval()
    tokens = torch.randint(0, model.config.vocab_size, (2, 4))

    activation_layer = model.blocks[0].feedforward.net[1]
    assert isinstance(activation_layer, expected_type)
    if activation == "leaky_relu":
        assert activation_layer.negative_slope == 0.01

    with torch.no_grad():
        logits = model(tokens)

    assert torch.isfinite(logits).all()
