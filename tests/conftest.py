import json
import random

import numpy as np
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
            "dtype": "uint16",
        },
        "output": {
            "manifest": str(tmp_path / "metadata" / "manifest.json"),
            "processed_dir": str(tmp_path / "processed"),
            "tokenized_dir": str(tmp_path / "tokenized"),
        },
    }


@pytest.fixture
def make_tokenized_dataset(tmp_path):
    counter = {"value": 0}

    def _make(
        *,
        train_tokens=(0, 1, 2, 3, 4, 5, 6, 7) * 8,
        validation_tokens=(7, 6, 5, 4, 3, 2, 1, 0) * 4,
        dtype="uint16",
        vocab_size=None,
        character_map=None,
        storage_dtype=None,
        write_train=True,
        write_validation=True,
        train_file="train.bin",
        validation_file="validation.bin",
        vocab_file="vocab.json",
    ):
        root = tmp_path / f"tokenized_data_{counter['value']}"
        counter["value"] += 1
        root.mkdir(parents=True, exist_ok=True)

        all_tokens = []
        if train_tokens is not None:
            all_tokens.extend(train_tokens)
        if validation_tokens is not None:
            all_tokens.extend(validation_tokens)
        if vocab_size is None:
            vocab_size = max(all_tokens, default=-1) + 1
        if character_map is None:
            character_map = {f"token_{i}": i for i in range(vocab_size)}
        if storage_dtype is None:
            storage_dtype = dtype

        vocab = {
            "type": "character",
            "vocab_size": vocab_size,
            "character_map": character_map,
            "storage_dtype": storage_dtype,
        }
        (root / vocab_file).write_text(
            json.dumps(vocab, ensure_ascii=False),
            encoding="utf-8",
        )

        numpy_dtype = np.dtype(dtype)
        if write_train and train_tokens is not None:
            np.asarray(train_tokens, dtype=numpy_dtype).tofile(root / train_file)
        if write_validation and validation_tokens is not None:
            np.asarray(validation_tokens, dtype=numpy_dtype).tofile(root / validation_file)

        return {
            "tokenized_dir": str(root),
            "train_file": train_file,
            "validation_file": validation_file,
            "vocab_file": vocab_file,
        }

    return _make
