from sys import argv
import yaml
import json
from pathlib import Path
from datetime import datetime

from nano_hafez.data import *


def main(path):
    # load configs first
    with open(path, encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # get data from the source
    if config['source']['provider'].lower() == 'ganjoor':
        src = GanjoorSource(
            poet=config['source']['poet'],
            local_dir=config['source']['local_dir'],
            repo_ref=config['source']['repository']['ref'],
        )

        poems = []
        for category in config['selection']['categories']:
            poems.extend(src.collect_poems(category, config['selection']['collect_child_categories']))
        
    else:
        raise ValueError(f"unknown source: {config['source']['provider']}")

    # normalize and process text
    processed_path = config['output']['processed_dir']+'/poems.jsonl'
    Path(processed_path).parent.mkdir(parents=True, exist_ok=True)
    with open(processed_path, 'w', encoding='utf-8') as f:
        for poem in poems:
            record = {
                'id': poem[2]['Id'],
                'url': poem[0],
                'text': normalize_verses(poem[2]['Verses'], config=config['normalization'])
            }
            f.write(json.dumps(record, ensure_ascii=False)+'\n')

    # split, tokenize and do other things
    print(processed_path)

    # write manifest as a report of the things we have done
    manifest_data = {
        'dataset': {
            'name': config['name'],
            'version': config['version']
        },
        'created_at': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'source': config['source'],
        'normalization': config['normalization'],
        'selection': config['selection'],
    }
    manifest_data['source']['raw_files_sha256'] = src.file_hashes

    with open(config['output']['manifest'], 'w', encoding='utf-8') as f:
        json.dump(manifest_data, f, indent=4, ensure_ascii=False)


if __name__=='__main__':
    if len(argv)<2:
        raise ValueError('missing argument (you must pass config path here)')
    main(argv[1])
