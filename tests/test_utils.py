import pytest
import torch

from nano_hafez.utils import setup_device


@pytest.mark.parametrize(
    ("cuda_available", "expected"),
    [(True, "cuda"), (False, "cpu")],
)
def test_setup_device_auto_selects_available_accelerator(
    monkeypatch, cuda_available, expected
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)

    assert setup_device({"train": {"device": "auto"}}) == expected


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:1", "mps"])
def test_setup_device_preserves_explicit_device(monkeypatch, device):
    def fail_if_called():
        raise AssertionError("explicit device should not query CUDA availability")

    monkeypatch.setattr(torch.cuda, "is_available", fail_if_called)

    assert setup_device({"train": {"device": device}}) == device
