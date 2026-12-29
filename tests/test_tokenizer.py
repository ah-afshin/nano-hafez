import hashlib
import json

import numpy as np
import pytest

from nano_hafez.data.tokenizer import get_vocab, save_tokens, save_vocab, tokenize


@pytest.fixture
def tokenizer_dirs(tmp_path):
    processed = tmp_path / "processed"
    tokenized = tmp_path / "tokenized"
    processed.mkdir()
    return processed, tokenized


def _tokenize_config(
    processed,
    tokenized,
    *,
    tokenizer_type="character",
    scope="full_dataset",
    dtype="uint16",
):
    return {
        "tokenizer": {
            "type": tokenizer_type,
            "vocabulary_scope": scope,
            "dtype": dtype,
        },
        "output": {
            "processed_dir": str(processed),
            "tokenized_dir": str(tokenized),
        },
    }


def _write_processed(processed, train_text, validation_text):
    (processed / "train.txt").write_text(train_text, encoding="utf-8")
    (processed / "validation.txt").write_text(validation_text, encoding="utf-8")


def test_get_vocab_is_sorted_and_deterministic():
    char_to_id, id_to_char, vocab_size = get_vocab("cabba")

    assert vocab_size == 3
    assert char_to_id == {"a": 0, "b": 1, "c": 2}
    assert id_to_char == {0: "a", 1: "b", 2: "c"}

    reordered = get_vocab("bbaca")
    assert reordered == (char_to_id, id_to_char, vocab_size)


def test_get_vocab_on_empty_text():
    assert get_vocab("") == ({}, {}, 0)


def test_vocabulary_mapping_round_trip_reconstructs_text():
    text = "سلام دنیا"
    char_to_id, id_to_char, _ = get_vocab(text)

    encoded = [char_to_id[ch] for ch in text]
    decoded = "".join(id_to_char[index] for index in encoded)

    assert decoded == text


def test_save_tokens_writes_binary_and_returns_sha256(tmp_path):
    path = tmp_path / "nested" / "tokens.bin"
    tokens = [0, 1, 2, 0]
    dtype = np.dtype(np.uint32)

    digest = save_tokens(tokens, path)

    raw = path.read_bytes()
    assert raw == np.asarray(tokens, dtype=dtype).tobytes()
    assert digest == hashlib.sha256(raw).hexdigest()
    assert np.frombuffer(raw, dtype=dtype).tolist() == tokens


@pytest.mark.parametrize("dtype_name", ["uint8", "uint16", "uint32", "uint64"])
def test_save_tokens_supports_storage_dtypes(tmp_path, dtype_name):
    path = tmp_path / dtype_name / "tokens.bin"
    tokens = [0, 1, 2, 3]
    dtype = np.dtype(dtype_name)

    digest = save_tokens(tokens, path, dtype=dtype)

    raw = path.read_bytes()
    assert raw == np.asarray(tokens, dtype=dtype).tobytes()
    assert digest == hashlib.sha256(raw).hexdigest()
    assert np.frombuffer(raw, dtype=dtype).tolist() == tokens


@pytest.mark.parametrize(
    ("dtype", "expected_name"),
    [
        (np.uint8, "uint8"),
        (np.uint16, "uint16"),
        (np.uint32, "uint32"),
        (np.uint64, "uint64"),
    ],
)
def test_save_vocab_writes_metadata_and_can_be_loaded(tmp_path, dtype, expected_name):
    path = tmp_path / "nested" / "vocab.json"
    char_map = {"a": 0, "ب": 1}

    save_vocab("character", 2, char_map, dtype, path)

    raw = path.read_text(encoding="utf-8")
    assert "ب" in raw
    loaded = json.loads(raw)
    assert loaded == {
        "type": "character",
        "vocab_size": 2,
        "character_map": char_map,
        "storage_dtype": expected_name,
    }


def test_save_vocab_rejects_vocab_size_mismatch(tmp_path):
    path = tmp_path / "vocab.json"

    with pytest.raises(AssertionError):
        save_vocab("character", 3, {"a": 0, "b": 1}, np.uint16, path)


def test_tokenize_full_dataset_scope_uses_shared_vocab(tokenizer_dirs):
    processed, tokenized = tokenizer_dirs
    _write_processed(processed, "abcab", "cde")

    config = _tokenize_config(processed, tokenized, scope="full_dataset", dtype="uint16")
    train_hash, validation_hash = tokenize(config)

    expected_map = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
    dtype = np.dtype(np.uint16)
    train_path = tokenized / "train.bin"
    validation_path = tokenized / "validation.bin"
    vocab_path = tokenized / "vocab.json"

    expected_train_raw = np.asarray([0, 1, 2, 0, 1], dtype=dtype).tobytes()
    expected_validation_raw = np.asarray([2, 3, 4], dtype=dtype).tobytes()
    assert train_path.read_bytes() == expected_train_raw
    assert validation_path.read_bytes() == expected_validation_raw
    assert train_hash == hashlib.sha256(expected_train_raw).hexdigest()
    assert validation_hash == hashlib.sha256(expected_validation_raw).hexdigest()

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    assert vocab["type"] == "character"
    assert vocab["vocab_size"] == 5
    assert vocab["character_map"] == expected_map
    assert vocab["storage_dtype"] == "uint16"

    inverse = {index: char for char, index in expected_map.items()}
    train_ids = np.frombuffer(train_path.read_bytes(), dtype=dtype).tolist()
    validation_ids = np.frombuffer(validation_path.read_bytes(), dtype=dtype).tolist()
    assert "".join(inverse[i] for i in train_ids) == "abcab"
    assert "".join(inverse[i] for i in validation_ids) == "cde"


def test_tokenize_train_dataset_scope_fits_on_train_only(tokenizer_dirs):
    processed, tokenized = tokenizer_dirs
    _write_processed(processed, "abca", "aba")

    config = _tokenize_config(processed, tokenized, scope="train_dataset", dtype="uint16")
    tokenize(config)

    dtype = np.dtype(np.uint16)
    vocab = json.loads((tokenized / "vocab.json").read_text(encoding="utf-8"))
    assert vocab["vocab_size"] == 3
    assert vocab["character_map"] == {"a": 0, "b": 1, "c": 2}
    assert vocab["storage_dtype"] == "uint16"
    assert (
        np.frombuffer((tokenized / "train.bin").read_bytes(), dtype=dtype).tolist()
        == [0, 1, 2, 0]
    )
    assert (
        np.frombuffer((tokenized / "validation.bin").read_bytes(), dtype=dtype).tolist()
        == [0, 1, 0]
    )


@pytest.mark.parametrize("dtype_name", ["uint8", "uint16", "uint32", "uint64"])
def test_tokenize_uses_configured_storage_dtype(tokenizer_dirs, dtype_name):
    processed, tokenized = tokenizer_dirs
    _write_processed(processed, "abca", "aba")

    config = _tokenize_config(processed, tokenized, dtype=dtype_name)
    tokenize(config)

    dtype = np.dtype(dtype_name)
    vocab = json.loads((tokenized / "vocab.json").read_text(encoding="utf-8"))
    assert vocab["storage_dtype"] == dtype_name
    assert (tokenized / "train.bin").read_bytes() == np.asarray(
        [0, 1, 2, 0], dtype=dtype
    ).tobytes()
    assert (tokenized / "validation.bin").read_bytes() == np.asarray(
        [0, 1, 0], dtype=dtype
    ).tobytes()


def test_tokenize_train_dataset_scope_rejects_unseen_validation_character(tokenizer_dirs):
    processed, tokenized = tokenizer_dirs
    _write_processed(processed, "abc", "abd")

    config = _tokenize_config(processed, tokenized, scope="train_dataset")

    with pytest.raises(KeyError):
        tokenize(config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"tokenizer_type": "word"},
        {"scope": "unknown_scope"},
        {"dtype": "int32"},
    ],
)
def test_tokenize_rejects_unsupported_configuration(tokenizer_dirs, overrides):
    processed, tokenized = tokenizer_dirs
    _write_processed(processed, "abc", "abc")

    config = _tokenize_config(processed, tokenized, **overrides)

    with pytest.raises(ValueError):
        tokenize(config)


def test_tokenize_rejects_vocab_larger_than_storage_dtype_capacity(tokenizer_dirs):
    processed, tokenized = tokenizer_dirs
    unique_text = "".join(chr(0x100 + i) for i in range(257))
    _write_processed(processed, unique_text, "")
    config = _tokenize_config(processed, tokenized, dtype="uint8")

    with pytest.raises(ValueError, match="exceeds"):
        tokenize(config)


def test_tokenize_records_character_vocab_type(tokenizer_dirs):
    processed, tokenized = tokenizer_dirs
    _write_processed(processed, "abc", "abc")

    tokenize(_tokenize_config(processed, tokenized))

    vocab = json.loads((tokenized / "vocab.json").read_text(encoding="utf-8"))
    assert vocab["type"] == "character"
