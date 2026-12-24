import random

import pytest
import torch

from nano_hafez.models.config import GPTConfig


@pytest.fixture(autouse=True)
def seed_everything():
    random.seed(0)
    torch.manual_seed(0)


@pytest.fixture
def normalization_config():
    return {
        "unicode_form": "NFC",
        "character_mapping": {
            "ي": "ی",
            "ى": "ی",
            "ك": "ک",
            "أ": "ا",
            "إ": "ا",
            "ٱ": "ا",
        },
        "remove_characters": ["\u0640", "\u200e", "\u200f"],
        "remove_categories": ["M"],
        "punctuation": "replace_with_space",
        "line_breaks": "replace_with_space",
        "zero_width_nonjoiner": "preserve",
        "nobreak_space": "replace_with_space",
        "whitespace": {
            "collapse_consecutive": True,
            "strip": True,
        },
    }


@pytest.fixture
def gpt_kwargs():
    return {
        "n_embed": 16,
        "n_heads": 2,
        "block_size": 8,
        "vocab_size": 13,
        "mlp_activ_func": "gelu",
        "tie_weights": True,
        "init_method": "nanogpt",
        "init_std": 0.02,
        "head_size": 8,
        "projection": True,
        "ff_hidden": 32,
        "n_layers": 2,
        "ff_dropout": 0.0,
        "embd_dropout": 0.0,
        "attn_dropout": 0.0,
        "residual_dropout": 0.0,
        "block_ln_bias": False,
        "final_ln_bias": False,
        "qkv_bias": False,
        "proj_bias": False,
        "mlp_bias": False,
        "head_bias": False,
        "negative_slope": None,
        "ln_eps": 1e-5,
    }


@pytest.fixture
def make_gpt_config(gpt_kwargs):
    def _make(**overrides):
        return GPTConfig(**{**gpt_kwargs, **overrides})

    return _make


@pytest.fixture
def dataset_config(tmp_path, normalization_config):
    return {
        "name": "test-hafez-dataset",
        "version": "0.0.1",
        "source": {
            "provider": "ganjoor",
            "poet": "hafez",
        },
        "selection": {
            "categories": ["/hafez/ghazal"],
            "collect_child_categories": True,
        },
        "normalization": normalization_config,
        "split": {
            "method": "random",
            "unit": "poem",
            "train_ratio": 0.6,
            "validation_ratio": 0.4,
            "seed": 418,
        },
        "tokenizer": {
            "type": "character",
            "vocabulary_scope": "full_dataset",
        },
        "output": {
            "manifest": str(tmp_path / "metadata" / "manifest.json"),
            "processed_dir": str(tmp_path / "processed"),
            "tokenized_dir": str(tmp_path / "tokenized"),
        },
    }
