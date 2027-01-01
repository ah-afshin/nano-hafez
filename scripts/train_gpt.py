from sys import argv
import yaml
import torch as pt
from pathlib import Path
import json
from datetime import datetime
import matplotlib.pyplot as plt

from nano_hafez.models import *
from nano_hafez.training import *



def plot_loss(losses: list[float], path: str = "loss.png") -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(losses, linewidth=0.8)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main(path):
    with open(path, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    pt.manual_seed(config['experiment']['seed'])
    resume = config['train'].get('resume_from')

    if config['train']['device'] == 'auto':
        # agnostic device setup
        device = 'cuda' if pt.cuda.is_available() else 'cpu'
    else:
        device = config['train']['device']

    data = TokenizedData(config['data'])
    model = GPT(GPTConfig(**config['model'], vocab_size=data.vocab_size))

    config["run_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    config['model']["vocab_size"] = data.vocab_size
    Path(config["output"]["manifest"]).parent.mkdir(parents=True, exist_ok=True)
    with open(config["output"]["manifest"], "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
    
    res, losses = train_gpt(model, data, config['train'], resume, config['output'], device)
    print(res)
    plot_loss(losses, Path(config["output"].get("loss_plot")))


if __name__=='__main__':
    if len(argv)<2:
        raise ValueError('missing argument (you must pass config path here)')
    main(argv[1])
