import json
import hashlib
from pathlib import Path



def get_vocab(text:str) -> tuple[dict, dict, int]:
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    chtoi = {ch:i for i,ch in enumerate(chars)}
    itoch = {i:ch for i,ch in enumerate(chars)}
    return chtoi, itoch, vocab_size


def save_tokens(tokens: list[int], path: Path|str) -> str:
    raw = json.dumps(tokens, separators=(',',':')).encode(encoding='utf-8')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def save_vocab(vocab_type: str, vocab_size: int, char_map: dict[str, int], path: Path|str) -> None:
    assert len(char_map.items())==vocab_size
    vocab_data = {
        "type": vocab_type,
        "vocab_size": vocab_size,
        "character_map": char_map,
        "storage_dtype": "uint16",
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(vocab_data, f, indent=4, ensure_ascii=False)


def tokenize(config: dict):
    train_path = config['output']['processed_dir']+'/train.txt'
    with open(train_path, 'r', encoding='utf-8') as f:
        train_data = f.read()

    validation_path = config['output']['processed_dir']+'/validation.txt'
    with open(validation_path, 'r', encoding='utf-8') as f:
            validation_data = f.read()

    if config['tokenizer']['type']=='character':
        pass # we don't really have any other type of tokenizition rn.
    else:
        raise ValueError(f"undefined tokenizer type: {config['tokenizer']['type']}")

    if config['tokenizer']['vocabulary_scope']=='full_dataset':
        chtoi, itoch, vocab_size = get_vocab(train_data+validation_data)
    elif config['tokenizer']['vocabulary_scope']=='train_dataset':
        chtoi, itoch, vocab_size = get_vocab(train_data)
    else:
        raise ValueError(f"undefined vocab scope: {config['tokenizer']['vocabulary_scope']}")

    train_tokens = [chtoi[ch] for ch in train_data]
    validation_tokens = [chtoi[ch] for ch in validation_data]

    train_bin_path = config['output']['tokenized_dir']+'/train.bin'
    val_bin_path = config['output']['tokenized_dir']+'/validation.bin'
    train_hash = save_tokens(train_tokens, train_bin_path)
    validation_hash = save_tokens(validation_tokens, val_bin_path)

    vocab_path = config['output']['tokenized_dir']+'/vocab.json'
    save_vocab(config['tokenizer']['type'], vocab_size, chtoi, vocab_path)
    return train_hash, validation_hash
