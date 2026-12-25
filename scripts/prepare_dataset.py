from sys import argv
import yaml
from nano_hafez.data import *


def create_source(config):
    if config['provider'].lower() == 'ganjoor':
        return GanjoorSource(
            poet=config['poet'],
            local_dir=config['local_dir'],
            repo_ref=config['repository']['ref'],
        )
        
    else:
        raise ValueError(f"unknown source: {config['provider']}")


def main(path):
    with open(path, encoding='utf-8') as f:
        config = yaml.safe_load(f)

    source = create_source(config['source'])

    res = build_dataset(source, config)
    print(res)

    train_hash, val_hash = tokenize(config)
    print(f'tokenized train data hash: {train_hash[:6]}')
    print(f'tokenized validation data hash: {val_hash[:6]}')


if __name__=='__main__':
    if len(argv)<2:
        raise ValueError('missing argument (you must pass config path here)')
    main(argv[1])
