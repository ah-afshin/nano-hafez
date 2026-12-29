from pathlib import Path
import torch


def save_checkpoint(
            path,
            model,
            optim,
            iteration: int,
            val_loss: float,
        ) -> None:
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optim.state_dict(),
        'iteration': iteration,
        'val_loss': val_loss,
    }

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(path: Path, model, optim, device):
    checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    optim.load_state_dict(checkpoint['optimizer_state_dict'])

    return checkpoint['iteration'], checkpoint['val_loss']
