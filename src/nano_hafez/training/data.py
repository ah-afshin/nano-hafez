import json
from pathlib import Path
import numpy as np
import torch as pt



class TokenizedData:
    """
    this class loads tokenized train and validation streams into CPU memory
    and samples random batches of contiguous token sequences.
    """
    # similar to karpathy's poor man's data loader in nanoGPT repo
    # just that we dont have any memmap or multi-process data loading
    # data is small, so we can just load every thing on RAM for now.
    # TODO: optimize for biger datasets
    
    DATATYPES = {
        'uint8': np.uint8,
        'uint16': np.uint16,
        'uint32': np.uint32,
        'uint64': np.uint64,
    }

    def __init__(self, config: dict):
        self.data_dir = Path(config['tokenized_dir'])
        vocab_path = self.data_dir / config['vocab_file']
        with vocab_path.open('r', encoding='utf-8') as f:
            self.vocab = json.load(f)

        self.vocab_size = self.vocab['vocab_size']
        dtype = self.vocab['storage_dtype']
        if dtype not in self.DATATYPES:
            raise ValueError(f'unsupported storage dtype: {dtype}')

        self.numpy_dtype = self.DATATYPES[dtype]
        self.storage_dtype = dtype
        character_map = self.vocab['character_map']

        if len(character_map) != self.vocab_size:
            raise ValueError('vocabulary size does not match character map')

        # load token streams into RAM
        self.train_data = self._load_split(config['train_file'])
        self.validation_data = self._load_split(config['validation_file'])

    def _load_split(self, filename: str) -> pt.Tensor:
        path = self.data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f'tokenized data file not found at {path}')
        
        array = np.fromfile(path, dtype=self.numpy_dtype)
        return pt.from_numpy(array.astype(np.int64)) # pytorch embedding layers expect integer token indices.

    def get_batch(
                self,
                split: str,
                batch_size: int,
                block_size: int,
                device: str | pt.device,
            ) -> tuple[pt.Tensor, pt.Tensor]:
        if split == 'train':
            data = self.train_data
        elif split == 'validation':
            data = self.validation_data
        else:
            raise ValueError(f'unknown split: {split}.')

        if len(data) <= block_size:
            raise ValueError(f'dataset must contain at least {block_size + 1} tokens (more than block size), got {len(data)}')

        # random starting positions
        # the random seed must be set in the main script that is calling this func
        ix = pt.randint(len(data) - block_size, (batch_size,))
        offsets = pt.arange(block_size)
        positions = ix.unsqueeze(1) + offsets.unsqueeze(0)

        x = data[positions]
        y = data[positions + 1]
        return x.to(device=device), y.to(device=device)
