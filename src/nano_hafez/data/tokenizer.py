import json
import hashlib
from pathlib import Path
import numpy as np



def get_vocab(text:str) -> tuple[dict, dict, int]:
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    chtoi = {ch:i for i,ch in enumerate(chars)}
    itoch = {i:ch for i,ch in enumerate(chars)}
    return chtoi, itoch, vocab_size


def save_tokens(tokens: list[int], path: Path|str, dtype=np.uint32) -> str:
    arr = np.asarray(tokens, dtype=dtype)
    raw = arr.tobytes()
    # raw = json.dumps(tokens, separators=(',',':')).encode(encoding='utf-8')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def save_vocab(vocab_type: str, vocab_size: int, char_map: dict[str, int], dtype, path: Path|str) -> None:
    assert len(char_map.items())==vocab_size
    vocab_data = {
        "type": vocab_type,
        "vocab_size": vocab_size,
        "character_map": char_map,
        "storage_dtype": np.dtype(dtype).name,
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

    dtype_map = {'uint8': np.uint8, 'uint16': np.uint16, 'uint32': np.uint32, 'uint64': np.uint64, }
    dtype_name = config['tokenizer']['dtype']
    if dtype_name not in dtype_map:
        raise ValueError(f"undefined dtype: {dtype_name}")

    dtype = dtype_map[dtype_name]
    capacity = int(np.iinfo(dtype).max) + 1
    if vocab_size > capacity:
        raise ValueError(f"vocab_size {vocab_size} exceeds {dtype_name} capacity ({capacity} distinct ids).")
    
    train_tokens = [chtoi[ch] for ch in train_data]
    validation_tokens = [chtoi[ch] for ch in validation_data]

    train_bin_path = config['output']['tokenized_dir']+'/train.bin'
    val_bin_path = config['output']['tokenized_dir']+'/validation.bin'    
    train_hash = save_tokens(train_tokens, train_bin_path, dtype=dtype)
    validation_hash = save_tokens(validation_tokens, val_bin_path, dtype=dtype)

    vocab_path = config['output']['tokenized_dir']+'/vocab.json'
    save_vocab(config['tokenizer']['type'], vocab_size, chtoi, dtype, vocab_path)
    return train_hash, validation_hash


def encode(text: str, character_map: dict[str, int]) -> list[int]:
    missing_chars = sorted(set(text) - set(character_map))
    if missing_chars:
        raise ValueError(f'unknown characters in prompt: {missing_chars!r}.')

    return [character_map[ch] for ch in text]


def decode(token_ids: list[int], character_map: dict[str, int]) -> str:
    id_to_char = {i:c for c,i in character_map.items()}

    return ''.join(id_to_char[token_id] for token_id in token_ids)
