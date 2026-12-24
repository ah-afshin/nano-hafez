import random
import json
from math import isclose
from pathlib import Path
from datetime import datetime

from .source import GanjoorSource
from .normalize import normalize_verses


def get_raw_data(config: dict, source) -> list[tuple[str, str, dict]]:
    poems = []
    for category in config['categories']:
        poems.extend(source.collect_poems(category, config['collect_child_categories']))
    return poems


def validate_records(records: list[dict]) -> None:
    if not records:
        raise ValueError('dataset is empty')

    ids = [record['id'] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate poem IDs found')

    for record in records:
        if not isinstance(record['text'], str) or not record['text'].strip():
            raise ValueError(f"empty text for poem ID: {record['id']}")


def get_records(raw_poems:list[tuple], config) -> list[dict]:
    return [{
            'id': poem[2]['Id'],
            'url': poem[0],
            'text': normalize_verses(poem[2]['Verses'], config=config)
        } for poem in raw_poems]


def save_records(records: list[dict], path:Path|str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False)+'\n')


def split_records(records: list[dict], config: dict) -> tuple[list[dict], list[dict]]:
    if not isclose(config['train_ratio'] + config['validation_ratio'], 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError('train_ratio and validation_ratio must sum to 1')

    if config['method'] == 'random':
        shuffled = records.copy()
        rng = random.Random(config['seed'])
        rng.shuffle(shuffled)
    elif config['method'] == 'sequential':
        shuffled = records.copy() # don't shuffle it actually
    else:
        raise ValueError(f"undefined split method: {config['method']}")

    if config['unit'] == 'poem':
        pass # maybe we added verse or category as units later
    else:
        raise ValueError(f"undefined split unit: {config['unit']}")

    split_idx = int(len(shuffled)*config['train_ratio'])
    train_records = shuffled[:split_idx]
    validation_records = shuffled[split_idx:]
    return train_records, validation_records


def save_text(records: list[dict], path:Path|str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    text = "\n\n".join([i['text'] for i in records])
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def create_manifest(config:dict, raw_file_hashes:list) -> None:
    manifest_data = {
        'dataset': {
            'name': config['name'],
            'version': config['version']
        },
        'created_at': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'source': config['source'],
        'selection': config['selection'],
        'normalization': config['normalization'],
        'split': config['split'],
        'tokenizer': config['tokenizer'],
    }
    config['source']['raw_files_sha256'] = raw_file_hashes

    path = config['output']['manifest']
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(manifest_data, f, indent=4, ensure_ascii=False)


def build_dataset(source, config):
    # get poems from the source
    poems = get_raw_data(config['selection'], source)

    # normalize and process text
    records = get_records(poems, config['normalization'])
    save_records(records, config['output']['processed_dir']+'/poems.jsonl')
    validate_records(records) # just make sure everything is fine

    # shuffle and split into train and validation set
    train, validate = split_records(records, config['split'])
    save_records(train, config['output']['processed_dir']+'/train.jsonl')
    save_records(validate, config['output']['processed_dir']+'/validation.jsonl')
    save_text(train, config['output']['processed_dir']+'/train.txt')
    save_text(validate, config['output']['processed_dir']+'/validation.txt')

    # write manifest as a report of the things we have done
    create_manifest(config, source.file_hashes)

    return {
            'train_set_size': len(train),
            'validation_set_size': len(validate),
            'manifest_path': config['output']['manifest'],
        }
