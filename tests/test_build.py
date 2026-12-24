import json
import re
from copy import deepcopy
from pathlib import Path

import pytest

from nano_hafez.data.build import (
    build_dataset,
    create_manifest,
    get_raw_data,
    get_records,
    save_records,
    save_text,
    split_records,
    validate_records,
)


class FakeSource:
    def __init__(self, poems_by_category, file_hashes=None):
        self.poems_by_category = poems_by_category
        self.file_hashes = file_hashes or {}
        self.calls = []

    def collect_poems(self, category_url, collect_child_categories=True):
        self.calls.append((category_url, collect_child_categories))
        return list(self.poems_by_category.get(category_url, []))


def _raw_poem(poem_id, verses, *, source_url="/hafez/ghazal", title="غزل"):
    return (
        source_url,
        title,
        {
            "Id": poem_id,
            "Verses": [{"Text": text} for text in verses],
        },
    )


def _records(count):
    return [{"id": i, "url": f"/poem/{i}", "text": f"متن {i}"} for i in range(count)]


def _read_jsonl(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_get_raw_data_collects_categories_in_order():
    first = _raw_poem(1, ["اول"])
    second = _raw_poem(2, ["دوم"])
    third = _raw_poem(3, ["سوم"], source_url="/hafez/ghazal/child")
    source = FakeSource({"/hafez/ghazal": [first, second], "/hafez/other": [third]})
    selection = {
        "categories": ["/hafez/ghazal", "/hafez/other"],
        "collect_child_categories": False,
    }

    poems = get_raw_data(selection, source)

    assert poems == [first, second, third]
    assert source.calls == [
        ("/hafez/ghazal", False),
        ("/hafez/other", False),
    ]


def test_get_records_normalizes_verses_and_preserves_metadata(normalization_config):
    raw_poems = [
        _raw_poem(
            42,
            ["سلام، دنیا", "علي كتاب"],
            source_url="/hafez/ghazal",
            title="غزل شماره ۴۲",
        )
    ]

    records = get_records(raw_poems, normalization_config)

    assert records == [
        {
            "id": 42,
            "url": "/hafez/ghazal",
            "text": "سلام دنیا\nعلی کتاب",
        }
    ]


def test_validate_records_accepts_valid_records():
    validate_records(_records(3))


def test_validate_records_rejects_empty_dataset():
    with pytest.raises(ValueError, match="empty"):
        validate_records([])


def test_validate_records_rejects_duplicate_poem_ids():
    records = [
        {"id": 7, "url": "/a", "text": "اول"},
        {"id": 7, "url": "/b", "text": "دوم"},
    ]

    with pytest.raises(ValueError, match="duplicate"):
        validate_records(records)


@pytest.mark.parametrize("bad_text", ["", "   ", "\n\t", 123, None])
def test_validate_records_rejects_invalid_text(bad_text):
    records = [{"id": 1, "url": "/a", "text": bad_text}]

    with pytest.raises(ValueError, match="empty text"):
        validate_records(records)


def test_save_records_writes_jsonl_with_utf8_text(tmp_path):
    path = tmp_path / "nested" / "poems.jsonl"
    records = [
        {"id": 1, "url": "/a", "text": "سلام"},
        {"id": 2, "url": "/b", "text": "دنیا\nخوب"},
    ]

    save_records(records, path)

    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    assert len(lines) == 2
    assert raw.endswith("\n")
    assert "سلام" in raw
    assert [json.loads(line) for line in lines] == records


def test_save_records_handles_empty_list(tmp_path):
    path = tmp_path / "poems.jsonl"

    save_records([], path)

    assert path.read_text(encoding="utf-8") == ""


def test_split_records_random_sizes_order_and_disjointness():
    records = _records(10)
    config = {
        "method": "random",
        "unit": "poem",
        "train_ratio": 0.7,
        "validation_ratio": 0.3,
        "seed": 17,
    }

    train, validation = split_records(records, config)

    assert len(train) == 7
    assert len(validation) == 3
    train_ids = [record["id"] for record in train]
    validation_ids = [record["id"] for record in validation]
    assert set(train_ids).isdisjoint(validation_ids)
    assert sorted(train_ids + validation_ids) == list(range(10))
    assert records == _records(10)


def test_split_records_random_is_reproducible_with_same_seed():
    records = _records(12)
    config = {
        "method": "random",
        "unit": "poem",
        "train_ratio": 0.75,
        "validation_ratio": 0.25,
        "seed": 23,
    }

    first = split_records(records, config)
    second = split_records(records, config)

    assert [[r["id"] for r in split] for split in first] == [
        [r["id"] for r in split] for split in second
    ]


def test_split_records_uses_integer_part_of_train_ratio():
    records = _records(5)
    config = {
        "method": "random",
        "unit": "poem",
        "train_ratio": 0.5,
        "validation_ratio": 0.5,
        "seed": 1,
    }

    train, validation = split_records(records, config)

    assert len(train) == 2
    assert len(validation) == 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"train_ratio": 0.8, "validation_ratio": 0.3},
        {"method": "unknown"},
        {"unit": "verse"},
    ],
)
def test_split_records_rejects_invalid_configuration(overrides):
    config = {
        "method": "random",
        "unit": "poem",
        "train_ratio": 0.8,
        "validation_ratio": 0.2,
        "seed": 1,
        **overrides,
    }

    with pytest.raises(ValueError):
        split_records(_records(5), config)


@pytest.mark.xfail(
    strict=True,
    reason="split_records assigns records.copy without calling it for sequential splits",
)
def test_split_records_sequential_preserves_input_order():
    records = _records(5)
    config = {
        "method": "sequential",
        "unit": "poem",
        "train_ratio": 0.6,
        "validation_ratio": 0.4,
        "seed": 1,
    }

    train, validation = split_records(records, config)

    assert [record["id"] for record in train] == [0, 1, 2]
    assert [record["id"] for record in validation] == [3, 4]


def test_save_text_separates_poems_and_preserves_verse_lines(tmp_path):
    path = tmp_path / "nested" / "train.txt"
    records = [
        {"id": 1, "url": "/a", "text": "بیت اول\nبیت دوم"},
        {"id": 2, "url": "/b", "text": "غزل دوم"},
        {"id": 3, "url": "/c", "text": "غزل سوم\nبیت آخر"},
    ]

    save_text(records, path)

    assert path.read_text(encoding="utf-8") == (
        "بیت اول\nبیت دوم\n\nغزل دوم\n\nغزل سوم\nبیت آخر"
    )


def test_save_text_on_empty_records_writes_empty_file(tmp_path):
    path = tmp_path / "validation.txt"

    save_text([], path)

    assert path.read_text(encoding="utf-8") == ""


def test_create_manifest_writes_configuration_and_hashes(dataset_config):
    config = deepcopy(dataset_config)
    hashes = ["hash-one", "hash-two"]

    create_manifest(config, hashes)

    manifest_path = config["output"]["manifest"]
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    assert manifest["dataset"] == {"name": config["name"], "version": config["version"]}
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", manifest["created_at"])
    assert manifest["source"]["provider"] == "ganjoor"
    assert manifest["source"]["poet"] == "hafez"
    assert manifest["source"]["raw_files_sha256"] == hashes
    assert manifest["selection"] == config["selection"]
    assert manifest["normalization"] == config["normalization"]
    assert manifest["split"] == config["split"]
    assert manifest["tokenizer"] == config["tokenizer"]
    assert config["source"]["raw_files_sha256"] == hashes


def test_build_dataset_writes_all_outputs_without_downloading(dataset_config):
    config = deepcopy(dataset_config)
    poems = [
        _raw_poem(1, ["سلام، دنیا", "علي"]),
        _raw_poem(2, ["بیت اول\nبیت دوم"]),
        _raw_poem(3, ["می\u200cخواهم"]),
        _raw_poem(4, ["ســـلام"]),
        _raw_poem(5, ["كتاب\u00a0خوب"]),
    ]
    source = FakeSource(
        {"/hafez/ghazal": poems},
        file_hashes={"/hafez/ghazal/_cat.json": "cat-hash", "/hafez/ghazal/sh1.json": "p-hash"},
    )

    result = build_dataset(source, config)

    assert result == {
        "train_set_size": 3,
        "validation_set_size": 2,
        "manifest_path": config["output"]["manifest"],
    }
    assert source.calls == [("/hafez/ghazal", True)]

    processed = config["output"]["processed_dir"]
    all_records = _read_jsonl(f"{processed}/poems.jsonl")
    train_records = _read_jsonl(f"{processed}/train.jsonl")
    validation_records = _read_jsonl(f"{processed}/validation.jsonl")

    assert [record["id"] for record in all_records] == [1, 2, 3, 4, 5]
    assert all_records[0]["text"] == "سلام دنیا\nعلی"
    assert all_records[1]["text"] == "بیت اول بیت دوم"
    assert all_records[2]["text"] == "می\u200cخواهم"
    assert all_records[3]["text"] == "سلام"
    assert all_records[4]["text"] == "کتاب خوب"

    assert len(train_records) == 3
    assert len(validation_records) == 2
    train_ids = {record["id"] for record in train_records}
    validation_ids = {record["id"] for record in validation_records}
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids | validation_ids == {1, 2, 3, 4, 5}

    train_text = Path(f"{processed}/train.txt").read_text(encoding="utf-8")
    validation_text = Path(f"{processed}/validation.txt").read_text(encoding="utf-8")
    assert train_text == "\n\n".join(record["text"] for record in train_records)
    assert validation_text == "\n\n".join(record["text"] for record in validation_records)

    manifest = json.loads(Path(config["output"]["manifest"]).read_text(encoding="utf-8"))
    assert manifest["source"]["raw_files_sha256"] == source.file_hashes
    assert manifest["dataset"]["name"] == config["name"]


def test_build_dataset_rejects_empty_source(dataset_config):
    config = deepcopy(dataset_config)
    source = FakeSource({"/hafez/ghazal": []})

    with pytest.raises(ValueError, match="empty"):
        build_dataset(source, config)


def test_build_dataset_rejects_duplicate_poem_ids(dataset_config):
    config = deepcopy(dataset_config)
    source = FakeSource(
        {
            "/hafez/ghazal": [
                _raw_poem(1, ["اول"]),
                _raw_poem(1, ["دوم"]),
            ]
        }
    )

    with pytest.raises(ValueError, match="duplicate"):
        build_dataset(source, config)
