import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from nano_hafez.data.build import build_dataset
from nano_hafez.data.tokenizer import tokenize
from nano_hafez.models.gpt import GPT


class FakeSource:
    def __init__(self, poems):
        self.poems = poems
        self.file_hashes = {"synthetic/category.json": "synthetic-hash"}

    def collect_poems(self, category_url, collect_child_categories=True):
        return list(self.poems)


def _raw_poem(poem_id, verses):
    return (
        "/hafez/ghazal",
        "غزل",
        {
            "Id": poem_id,
            "Verses": [{"Text": text} for text in verses],
        },
    )


def test_synthetic_dataset_to_gpt_training_step_cpu_only(
    dataset_config, make_gpt_config, tmp_path
):
    config = deepcopy(dataset_config)
    poems = [
        _raw_poem(1, ["سلام دنیا، ای دوست", "دل من روشن است"]),
        _raw_poem(2, ["می\u200cخواهم که بدانی", "علي كتاب را خواند"]),
        _raw_poem(3, ["شب و روز در این راه", "امید من باقی است"]),
        _raw_poem(4, ["بیت اول، بیت دوم", "ســـلام ای آفتاب"]),
        _raw_poem(5, ["دل من روشن است", "سلام دنیا"]),
    ]
    source = FakeSource(poems)

    build_result = build_dataset(source, config)
    assert build_result["train_set_size"] == 3
    assert build_result["validation_set_size"] == 2

    train_hash, validation_hash = tokenize(config)
    assert len(train_hash) == 64
    assert len(validation_hash) == 64

    tokenized_dir = Path(config["output"]["tokenized_dir"])
    vocab = json.loads((tokenized_dir / "vocab.json").read_text(encoding="utf-8"))
    assert vocab["type"] == "character"
    assert vocab["storage_dtype"] == "uint16"
    dtype = np.dtype(vocab["storage_dtype"])
    train_tokens = np.fromfile(tokenized_dir / "train.bin", dtype=dtype).tolist()
    validation_tokens = np.fromfile(
        tokenized_dir / "validation.bin", dtype=dtype
    ).tolist()
    assert vocab["vocab_size"] == len(vocab["character_map"])
    assert len(train_tokens) > 2
    assert validation_tokens

    block_size = 16
    assert len(train_tokens) > block_size
    window = train_tokens[: block_size + 1]
    inputs = torch.tensor([window[:-1]], dtype=torch.long)
    targets = torch.tensor([window[1:]], dtype=torch.long)

    model_config = make_gpt_config(
        vocab_size=vocab["vocab_size"],
        block_size=block_size,
        n_embed=16,
        n_heads=2,
        head_size=8,
        projection=True,
        ff_hidden=32,
        n_layers=2,
        tie_weights=True,
        init_method="nanogpt",
        init_std=0.02,
    )
    torch.manual_seed(11)
    model = GPT(model_config)
    model.train()

    logits = model(inputs)
    assert logits.shape == (1, block_size, vocab["vocab_size"])
    assert torch.isfinite(logits).all()

    loss = F.cross_entropy(logits.reshape(-1, vocab["vocab_size"]), targets.reshape(-1))
    assert torch.isfinite(loss)
    loss.backward()

    gradients = [parameter.grad for parameter in model.parameters()]
    assert any(gradient is not None for gradient in gradients)
    assert all(
        gradient is not None and torch.isfinite(gradient).all()
        for gradient in gradients
    )
