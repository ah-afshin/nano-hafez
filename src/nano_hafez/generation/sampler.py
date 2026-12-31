import torch as pt
from torch import nn
from torch.nn import functional as F


@pt.no_grad()
def generate(
            model: nn.Module,
            idx: pt.Tensor,
            max_new_tokens: int,
            temperature: float = 1.0,
            top_k: int | None = None,
        ) -> pt.Tensor:
    """
    Generate tokens autoregressively.

    Args:
        model: Trained GPT model.
        idx: Initial token IDs with shape [batch_size, sequence_length].
        max_new_tokens: Number of tokens to generate.
        temperature: Sampling temperature. Zero enables greedy decoding.
        top_k: Keep only the k most likely next tokens. None disables filtering.

    Returns:
        Input tokens followed by generated tokens.
    """
    assert idx.ndim == 2 and idx.size(1) != 0
    assert idx.dtype == pt.long
    assert max_new_tokens >= 0
    assert temperature >= 0
    assert top_k is None or top_k >= 1

    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size:] # crop the context to the context window
        logits = model(idx_cond)[:, -1, :] 

        if temperature == 0: # greedy decoding.
            idx_next = pt.argmax(logits, dim=-1, keepdim=True)

        else:
            logits = logits / temperature

            # filter the distribution (use top-k preds only)
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                threshold = pt.topk(logits, k, dim=-1).values[:, [-1]]
                logits = logits.masked_fill(logits<threshold, float('-inf'))

                probabilities = F.softmax(logits, dim=-1)
                idx_next = pt.multinomial(probabilities, num_samples=1)

            idx = pt.cat((idx, idx_next), dim=1)
    return idx
