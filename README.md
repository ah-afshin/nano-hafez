# Nano Hafez

A character-level GPT trained on Hafez poems.

This is an educational project inspired by Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and the [Neural Networks: Zero to Hero](https://github.com/karpathy/ng-video-lecture) series. The goal was to build a small GPT-style language model from scratch and experiment with autoregressive text generation.

## Overview
The project includes:

- Dataset: Hafez's ghazals collected from [Ganjoor](https://github.com/ganjoor/ganjoor-data).
- Preprocessing: persian text normalization and a reproducible poem-level train/validation split.
- Tokenizer: character-level vocabulary.
- Model: a decoder-only transformer with causal multi-head self-attention, learned positional embeddings, and feed-forward blocks (inspired by GPT2 architecture).
- Training: AdamW optimizer, learning rate scheduling, and validation loss based checkpoint selection.
- Generation: autoregressive sampling with temperature and optional top-k filtering.

## Setup
The project uses Python 3.10 and the training environment was configured with PyTorch 2.7.0 (CUDA 11.8).

Install the project and its dependencies as follows:
```bash
pip install -e .
```

For a different CUDA version or a CPU-only environment, install a compatible PyTorch build and adjust the project dependency configuration if needed.

## Usage
Prepare the dataset:
```bash
python scripts/prepare_dataset.py configs/dataset.yaml
```

Train the model:
```bash
python scripts/train_gpt.py path_to_training_config.yaml
```

Generate text using a training run's manifest:
```bash
python scripts/generate.py path_to_run_manifest.json \
    --prompt "الا یا ایها الساقی" \
    --max-new-tokens 400 \
    --temperature 0.8 \
    --top-k 20
```

## Results
The best validation loss in the recorded training run was 1.7803, reached at iteration 2250. The model learned some of the character and word patterns present in Hafez's poetry, but its generated passages do not consistently preserve semantic coherence.

See [`reports/experiments.md`](./reports/experiments.md) for the training observations and loss curve.

## Limitations
This is a small character-level model trained on a very limited corpus. It has approximately 10.5 million parameters and mainly captures local textual patterns. Given its size and the very small amount of training data, it cannot be expected to learn natural-language concepts and meanings; consequently, it has limited context and does not reliably generate coherent poetry.

The core of the project has been implemented, and the intended experiment can currently be performed; however,  the logging and early stopping are not implemented yet, and multi-process data loading is not required at this stage.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

This project was created for learning purposes.I’ve tried to write clear and well-documented code.If you notice any issues or have suggestions, please let me know! 🌱