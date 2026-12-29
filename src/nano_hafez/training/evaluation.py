import torch as pt
from torch import nn
from torch.nn import functional as F

from .data import TokenizedData



@pt.no_grad
def estimate_loss(
            model: nn.Module,
            data: TokenizedData,
            batch_size: int,
            block_size: int,
            eval_iters: int,
            device
        ) -> dict[str, float]:
    model.eval()
    results = {}

    for split in ('train', 'validation'):
        losses = pt.zeros(eval_iters, device=device)
        for itr in range(eval_iters):
            x, y = data.get_batch(split, batch_size, block_size, device)
            logits = model(x)

            loss = F.cross_entropy(logits.reshape(-1, model.config.vocab_size), y.reshape(-1))
            losses[itr] = loss

        results[split] = losses.mean().item()
    return results
