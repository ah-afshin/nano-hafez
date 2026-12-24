import hashlib
import json

import pytest

from nano_hafez.data.tokenizer import get_vocab, save_tokens, save_vocab, tokenize


@pytest.fixture
def tokenizer_dirs(tmp_path):
    processed = tmp_path / "processed"
    tokenized = tmp_path / "tokenized"
    processed.mkdir()
    return processed, tokenized


def _tokenize_config(processed, tokenized, *, tokenizer_type="character", scope="full_dataset"):
    return {
        "tokenizer": {
            "type": tokenizer_type,
            "vocabulary_scope": scope,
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


def test_save_tokens_writes_json_and_returns_sha256(tmp_path):
    path = tmp_path / "nested" / "tokens.bin"

    digest = save_tokens([0, 1, 2, 0], path)

    raw = path.read_bytes()
    assert raw == b"[0,1,2,0]"
    assert digest == hashlib.sha256(raw).hexdigest()
    assert json.loads(raw.decode("utf-8")) == [0, 1, 2, 0]


def test_save_vocab_writes_metadata_and_can_be_loaded(tmp_path):
    path = tmp_path / "nested" / "vocab.json"
    char_map = {"a": 0, "ب": 1}

    save_vocab("character", 2, char_map, path)

    raw = path.read_text(encoding="utf-8")
    assert "ب" in raw
    loaded = json.loads(raw)
    assert loaded == {
        "type": "character",
        "vocab_size": 2,
        "character_map": char_map,
        "storage_dtype": "uint16",
    }


def test_save_vocab_rejects_vocab_size_mismatch(tmp_path):
    path = tmp_path / "vocab.json"

    with pytest.raises(AssertionError):
        save_vocab("character", 3, {"a": 0, "b": 1}, path)


def test_tokenize_full_dataset_scope_uses_shared_vocab(tokenizer_dirs):
    processed, tokenized = tokenizer_dirs
    _write_processed(processed, "abcab", "cde")

    config = _tokenize_config(processed, tokenized, scope="full_dataset")
    train_hash, validation_hash = tokenize(config)

    expected_map = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
    train_path = tokenized / "train.bin"
    validation_path = tokenized / "validation.bin"
    vocab_path = tokenized / "vocab.json"

    assert train_path.read_bytes() == b"[0,1,2,0,1]"
    assert validation_path.read_bytes() == b"[2,3,4]"
    assert train_hash == hashlib.sha256(train_path.read_bytes()).hexdigest()
    assert validation_hash == hashlib.sha256(validation_path.read_bytes()).hexdigest()

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    assert vocab["vocab_size"] == 5
    assert vocab["character_map"] == expected_map
    assert vocab["storage_dtype"] == "uint16"

    inverse = {index: char for char, index in expected_map.items()}
    train_decoded = "".join(inverse[i] for i in json.loads(train_path.read_text("utf-8")))
    validation_decoded = "".join(
        inverse[i] for i in json.loads(validation_path.read_text("utf-8"))
    )
    assert train_decoded == "abcab"
    assert validation_decoded == "cde"


def test_tokenize_train_dataset_scope_fits_on_train_only(tokenizer_dirs):
    processed, tokenized = tokenizer_dirs
    _write_processed(processed, "abca", "aba")

    config = _tokenize_config(processed, tokenized, scope="train_dataset")
    tokenize(config)

    vocab = json.loads((tokenized / "vocab.json").read_text(encoding="utf-8"))
    assert vocab["vocab_size"] == 3
    assert vocab["character_map"] == {"a": 0, "b": 1, "c": 2}
    assert json.loads((tokenized / "train.bin").read_text("utf-8")) == [0, 1, 2, 0]
    assert json.loads((tokenized / "validation.bin").read_text("utf-8")) == [0, 1, 0]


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
    ],
)
def test_tokenize_rejects_unsupported_configuration(tokenizer_dirs, overrides):
    processed, tokenized = tokenizer_dirs
    _write_processed(processed, "abc", "abc")

    config = _tokenize_config(processed, tokenized, **overrides)

    with pytest.raises(ValueError):
        tokenize(config)


@pytest.mark.xfail(
    strict=True,
    reason="tokenize passes the entire config dict as vocab_type to save_vocab",
)
def test_tokenize_records_character_vocab_type(tokenizer_dirs):
    processed, tokenized = tokenizer_dirs
    _write_processed(processed, "abc", "abc")

    tokenize(_tokenize_config(processed, tokenized))

    vocab = json.loads((tokenized / "vocab.json").read_text(encoding="utf-8"))
    assert vocab["type"] == "character"
