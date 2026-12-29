import importlib.util
import json
from pathlib import Path

import torch
import yaml


def _load_train_script():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_gpt.py"
    spec = importlib.util.spec_from_file_location("nano_hafez_train_script", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_script_runs_tokenized_data_training_and_writes_manifest(
    make_tokenized_dataset, tmp_path
):
    data_config = make_tokenized_dataset(
        train_tokens=list(range(8)) * 8,
        validation_tokens=list(range(8)) * 4,
        vocab_size=8,
        dtype="uint16",
    )
    output_dir = tmp_path / "script_outputs"
    config = {
        "experiment": {"name": "script-smoke-test", "seed": 0},
        "data": data_config,
        "model": {
            "n_embed": 16,
            "n_heads": 2,
            "block_size": 4,
            "mlp_activ_func": "gelu",
            "ln_eps": 1e-5,
            "tie_weights": True,
            "init_method": "nanogpt",
            "init_std": 0.02,
            "head_size": 8,
            "projection": True,
            "ff_hidden": 32,
            "n_layers": 1,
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
        },
        "train": {
            "device": "cpu",
            "batch_size": 2,
            "max_iters": 2,
            "lr": 1e-3,
            "betas": [0.9, 0.99],
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "decay_lr": True,
            "warmup_iters": 1,
            "lr_decay_iters": 5,
            "min_lr": 1e-4,
            "eval_interval": 1,
            "eval_iters": 1,
        },
        "output": {
            "best_iter_checkpoint": str(output_dir / "best.pt"),
            "last_iter_checkpoint": str(output_dir / "last.pt"),
            "manifest": str(output_dir / "nested" / "manifest.json"),
        },
    }
    config_path = tmp_path / "train_config.yaml"
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    module = _load_train_script()
    module.main(str(config_path))

    manifest_path = Path(config["output"]["manifest"])
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["experiment"]["name"] == "script-smoke-test"
    assert manifest["data"] == data_config
    assert manifest["model"]["vocab_size"] == 8
    assert manifest["train"]["max_iters"] == 2
    assert isinstance(manifest["run_time"], str)
    assert manifest["run_time"]

    best_path = Path(config["output"]["best_iter_checkpoint"])
    last_path = Path(config["output"]["last_iter_checkpoint"])
    assert best_path.is_file()
    assert last_path.is_file()
    best_checkpoint = torch.load(best_path, map_location="cpu")
    last_checkpoint = torch.load(last_path, map_location="cpu")
    assert 0 <= best_checkpoint["iteration"] < 2
    assert last_checkpoint["iteration"] == 1
