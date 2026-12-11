from sys import argv
import yaml
import json
from datetime import datetime

from nano_hafez.data import *


def main(path):
    # load configs first
    with open(path) as f:
        config = yaml.safe_load(f)

    # get data from the source
    if config['source']['provider'].lower() == 'ganjoor':
        src = GanjoorSource(
            poet=config['source']['poet'],
            local_dir=config['source']['local_dir'],
            repo_ref=config['source']['repository']['ref'],
        )

        for category in config['selection']['categories']:
            poems = src.collect_poems(category, config['selection']['collect_child_categories'])
        
    else:
        raise ValueError(f"unknown source: {config['source']['provider']}")

    #do things
    print(poems[:3])

    # write manifest as a report of the things we have done
    manifest_data = {
        'dataset': {
            'name': config['name'],
            'version': config['version']
        },
        'created_at': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'source': config['source'],
        'selection': config['selection'],
    }
    manifest_data['source']['raw_files_sha256'] = src.file_hashes

    with open(config['output']['manifest'], 'w') as f:
        json.dump(manifest_data, f, indent=4, ensure_ascii=False)


if __name__=='__main__':
    if len(argv)<2:
        raise ValueError('missing argument (you must pass config path here)')
    main(argv[1])
