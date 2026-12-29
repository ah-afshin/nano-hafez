import torch as pt


def setup_device(config: dict):
    if config['train']['device'] == 'auto':
        # agnostic device setup
        return 'cuda' if pt.cuda.is_available() else 'cpu'
    else:
        return config['train']['device']
