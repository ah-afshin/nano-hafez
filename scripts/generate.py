import argparse
import json
from pathlib import Path

import torch as pt

from nano_hafez.models import GPT, GPTConfig
from nano_hafez.generation import generate
from nano_hafez.data.tokenizer import encode, decode


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    path = Path(path).expanduser()

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


def load_model(manifest: dict, device: pt.device) -> GPT:
    model_config = GPTConfig(**manifest['model'])
    model = GPT(model_config).to(device)

    checkpoint_path = resolve_path(
        manifest['output']['best_iter_checkpoint']
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f'Checkpoint not found: {checkpoint_path}'
        )

    checkpoint = pt.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    state_dict = checkpoint['model_state_dict']
    model.load_state_dict(state_dict)

    model.eval()

    return model


def load_vocabulary(manifest: dict) -> dict[str, int]:
    data_config = manifest['data']

    vocab_path = (
        resolve_path(data_config['tokenized_dir'])
        / data_config['vocab_file']
    )

    if not vocab_path.is_file():
        raise FileNotFoundError(
            f'Vocabulary file not found: {vocab_path}'
        )

    with vocab_path.open('r', encoding='utf-8') as f:
        vocab = json.load(f)

    character_map = vocab['character_map']

    if len(character_map) != vocab['vocab_size']:
        raise ValueError('Invalid vocabulary file.')

    if vocab['vocab_size'] != manifest['model']['vocab_size']:
        raise ValueError(
            'Vocabulary size does not match the model configuration.'
        )

    return character_map


def main():
    parser = argparse.ArgumentParser(
        description='Generate Hafez-style poetry using a trained GPT model.'
    )

    parser.add_argument(
        'manifest',
        type=Path,
        help='Path to the training run manifest.'
    )

    parser.add_argument(
        '--prompt',
        type=str,
        default='الا یا ایها الساقی',
        help='Initial text prompt.'
    )

    parser.add_argument(
        '--max-new-tokens',
        type=int,
        default=400,
        help='Number of characters to generate.'
    )

    parser.add_argument(
        '--temperature',
        type=float,
        default=1.0,
        help='Sampling temperature. Use 0 for greedy decoding.'
    )

    parser.add_argument(
        '--top-k',
        type=int,
        default=None,
        help='Top-k filtering. Use 0 to disable it.'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=418,
        help='Random seed for reproducible sampling.'
    )

    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        help='Device to use: auto, cpu, cuda, cuda:0, etc.'
    )

    args = parser.parse_args()

    manifest_path = resolve_path(args.manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Run manifest not found: {manifest_path}')
    with manifest_path.open('r', encoding='utf-8') as f:
        manifest = json.load(f)

    if args.device == 'auto':
        # agnostic device setup
        device = 'cuda' if pt.cuda.is_available() else 'cpu'
    else:
        device = args.device
    print(f'Device: {device}')    
    pt.manual_seed(args.seed)

    model = load_model(manifest, device)
    character_map = load_vocabulary(manifest)
    print(f'Checkpoint: {manifest["output"]["best_iter_checkpoint"]}')

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'total parameters: {total_params:,} ({total_params / 1e6:.3f}M)')
    print(f'trainable parameters: {trainable_params:,} ({trainable_params / 1e6:.3f}M)')

    # encode the prompt.
    prompt_ids = encode(args.prompt, character_map)
    input_ids = pt.tensor(
        [prompt_ids],
        dtype=pt.long,
        device=device,
    )
    
    top_k = None if args.top_k == 0 else args.top_k
    output_ids = generate(model, input_ids, args.max_new_tokens, args.temperature, top_k)
    generated_text = decode(output_ids[0].tolist(), character_map)

    print('\n--- Generated text ---\n')
    print(generated_text)


if __name__ == '__main__':
    main()
