import numpy as np
import pytest
import torch

from nano_hafez.training import TokenizedData


def test_loads_vocab_and_binary_splits_as_int64_tensors(make_tokenized_dataset):
    config = make_tokenized_dataset(
        train_tokens=[0, 4, 2, 1, 3],
        validation_tokens=[3, 1, 0],
        vocab_size=5,
        dtype="uint16",
    )

    data = TokenizedData(config)

    assert data.vocab_size == 5
    assert data.storage_dtype == "uint16"
    assert data.numpy_dtype is np.uint16
    assert data.vocab["vocab_size"] == 5
    assert data.vocab["character_map"] == {f"token_{i}": i for i in range(5)}
    assert data.train_data.dtype == torch.int64
    assert data.validation_data.dtype == torch.int64
    assert data.train_data.tolist() == [0, 4, 2, 1, 3]
    assert data.validation_data.tolist() == [3, 1, 0]
    assert data.train_data.device.type == "cpu"


@pytest.mark.parametrize("dtype_name", ["uint8", "uint16", "uint32", "uint64"])
def test_supports_all_configured_storage_dtypes(make_tokenized_dataset, dtype_name):
    config = make_tokenized_dataset(
        train_tokens=[0, 1, 2, 3],
        validation_tokens=[3, 2, 1],
        vocab_size=4,
        dtype=dtype_name,
    )

    data = TokenizedData(config)

    assert data.storage_dtype == dtype_name
    assert data.numpy_dtype is getattr(np, dtype_name)
    assert data.train_data.dtype == torch.int64
    assert data.train_data.tolist() == [0, 1, 2, 3]
    assert data.validation_data.tolist() == [3, 2, 1]


def test_rejects_unsupported_storage_dtype(make_tokenized_dataset):
    config = make_tokenized_dataset(
        train_tokens=[0, 1, 2],
        validation_tokens=[2, 1, 0],
        vocab_size=3,
        storage_dtype="float32",
    )

    with pytest.raises(ValueError, match="unsupported storage dtype"):
        TokenizedData(config)


def test_rejects_vocabulary_size_mismatch(make_tokenized_dataset):
    config = make_tokenized_dataset(
        train_tokens=[0, 1, 2],
        validation_tokens=[2, 1, 0],
        vocab_size=4,
        character_map={"a": 0, "b": 1, "c": 2},
    )

    with pytest.raises(ValueError, match="vocabulary size"):
        TokenizedData(config)


@pytest.mark.parametrize(
    ("write_train", "write_validation", "missing_file"),
    [
        (False, True, "train.bin"),
        (True, False, "validation.bin"),
    ],
)
def test_missing_split_file_raises(
    make_tokenized_dataset, write_train, write_validation, missing_file
):
    config = make_tokenized_dataset(
        train_tokens=[0, 1, 2],
        validation_tokens=[2, 1, 0],
        vocab_size=3,
        write_train=write_train,
        write_validation=write_validation,
    )

    with pytest.raises(FileNotFoundError, match=missing_file):
        TokenizedData(config)


def test_get_batch_returns_contiguous_shifted_windows(make_tokenized_dataset):
    config = make_tokenized_dataset(
        train_tokens=list(range(20)),
        validation_tokens=list(range(100, 110)),
        vocab_size=110,
        dtype="uint16",
    )
    data = TokenizedData(config)

    torch.manual_seed(123)
    inputs, targets = data.get_batch("train", batch_size=3, block_size=4, device="cpu")

    assert inputs.shape == (3, 4)
    assert targets.shape == (3, 4)
    assert inputs.dtype == torch.int64
    assert targets.dtype == torch.int64
    assert inputs.device.type == "cpu"
    assert targets.device.type == "cpu"
    assert torch.equal(targets[:, :-1], inputs[:, 1:])
    assert torch.equal(targets[:, -1], inputs[:, -1] + 1)
    for row in inputs:
        assert torch.equal(row, torch.arange(row[0].item(), row[0].item() + 4))

    torch.manual_seed(123)
    val_inputs, val_targets = data.get_batch(
        "validation", batch_size=2, block_size=3, device="cpu"
    )

    assert val_inputs.shape == (2, 3)
    assert val_targets.shape == (2, 3)
    assert (val_inputs >= 100).all()
    assert torch.equal(val_targets[:, :-1], val_inputs[:, 1:])
    assert torch.equal(val_targets[:, -1], val_inputs[:, -1] + 1)


def test_get_batch_is_reproducible_with_same_seed(make_tokenized_dataset):
    config = make_tokenized_dataset(
        train_tokens=list(range(20)),
        validation_tokens=list(range(10)),
        vocab_size=20,
    )
    data = TokenizedData(config)

    torch.manual_seed(7)
    first_inputs, first_targets = data.get_batch("train", 4, 5, "cpu")
    torch.manual_seed(7)
    second_inputs, second_targets = data.get_batch("train", 4, 5, "cpu")

    assert torch.equal(first_inputs, second_inputs)
    assert torch.equal(first_targets, second_targets)


def test_get_batch_accepts_minimum_length_block_size_plus_one(make_tokenized_dataset):
    config = make_tokenized_dataset(
        train_tokens=[0, 1, 2, 3, 4],
        validation_tokens=[4, 3, 2, 1, 0],
        vocab_size=5,
    )
    data = TokenizedData(config)

    inputs, targets = data.get_batch("train", batch_size=2, block_size=4, device="cpu")

    assert torch.equal(inputs, torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]))
    assert torch.equal(targets, torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]]))


@pytest.mark.parametrize("split", ["train", "validation"])
def test_get_batch_rejects_data_not_longer_than_block_size(
    make_tokenized_dataset, split
):
    config = make_tokenized_dataset(
        train_tokens=[0, 1, 2],
        validation_tokens=[2, 1, 0],
        vocab_size=3,
    )
    data = TokenizedData(config)

    with pytest.raises(ValueError, match="more than block size"):
        data.get_batch(split, batch_size=2, block_size=3, device="cpu")


def test_get_batch_rejects_unknown_split(make_tokenized_dataset):
    config = make_tokenized_dataset(
        train_tokens=[0, 1, 2, 3, 4],
        validation_tokens=[4, 3, 2, 1, 0],
        vocab_size=5,
    )
    data = TokenizedData(config)

    with pytest.raises(ValueError, match="unknown split"):
        data.get_batch("test", batch_size=2, block_size=2, device="cpu")
