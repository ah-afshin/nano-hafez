import math
import torch as pt
from torch import nn
from tqdm import tqdm

from .checkpoint import save_checkpoint, load_checkpoint
from .data import TokenizedData
from .evaluation import estimate_loss



class LRScheduler:
    def __init__(self, config:dict):
        self.warmup_iters = config['warmup_iters']
        self.learning_rate = config['lr']
        self.lr_decay_iters = config.get('lr_decay_iters')
        self.min_lr = config['min_lr']
        
        self.decay_lr = config.get('decay_lr', True)

        if self.min_lr < 0 or self.min_lr > self.learning_rate:
            raise ValueError('min_lr must be between 0 and lr')

        if self.decay_lr:
            if self.lr_decay_iters is None:
                raise ValueError('lr_decay_iters must be provided when decay_lr is enabled')
            if self.lr_decay_iters <= self.warmup_iters:
                raise ValueError('lr_decay_iters must be greater than warmup_iters')

    def __call__(self, itr:int) -> float:
        # 1) linear warmup for warmup_iters steps
        if itr < self.warmup_iters:
            return self.learning_rate * (itr + 1) / (self.warmup_iters + 1)
        # 2) constant learning rate after warmup if there's no decay
        if not self.decay_lr:
            return self.learning_rate
        # 3) if it > lr_decay_iters, return min learning rate
        if itr > self.lr_decay_iters:
            return self.min_lr
        # 4) in between, use cosine decay down to min learning rate
        decay_ratio = (itr - self.warmup_iters) / (self.lr_decay_iters - self.warmup_iters)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
        return self.min_lr + coeff * (self.learning_rate - self.min_lr)


def configure_optimizer(
            model: nn.Module,
            config: dict
        ) -> pt.optim.Optimizer:
    """
    config adamW with separate weight-decay and no-decay groups.
    params with at least two dim get weight decay,
    1-dim params, (namely biases and LayerNorm weights) don't.
    """

    decay_params = []
    no_decay_params = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if parameter.dim() >= 2:
            decay_params.append(parameter)
        else:
            no_decay_params.append(parameter)

    param_groups = []
    if decay_params:
        param_groups.append({
            'params': decay_params,
            'weight_decay': config['weight_decay'],
        })
    if no_decay_params:
        param_groups.append({
            'params': no_decay_params,
            'weight_decay': 0.0,
        })

    return pt.optim.AdamW(
        param_groups,
        lr=config['lr'],
        betas=tuple(config['betas']),
    )


def train_gpt(
            model: nn.Module,
            data: TokenizedData,
            config: dict,
            # logger, # TODO: add logger
            resume,
            output_cnfg,
            device
        ) -> dict:
    assert config['max_iters'] > 0
    assert config['batch_size'] > 0
    assert config['eval_interval'] > 0 or config['eval_iters'] > 0
    assert config['weight_decay'] >= 0
    assert len(config['betas']) == 2 and all(0 <= beta < 1 for beta in config['betas'])
    
    grad_clip = config.get('grad_clip')
    assert grad_clip is None or grad_clip >= 0

    best_loss = float('inf')
    best_itr = None
    start_iter = 0
    # patience_counter = 0 # TODO: add optional early stopping
    
    model.to(device=device)
    optim = configure_optimizer(model, config)
    scheduler = LRScheduler(config)
    criterion = nn.CrossEntropyLoss()

    block_size = model.config.block_size
    batch_size = config['batch_size']
    max_iters = config['max_iters']

    if resume:
        start_iter, best_loss = load_checkpoint(resume, model, optim, device)
        assert start_iter < max_iters

    progress_bar = tqdm(range(start_iter, max_iters), desc='Training')
    loss_history = []
    for itr in progress_bar:
        model.train()
        x, y = data.get_batch('train', batch_size, block_size, device)

        lr = scheduler(itr)
        for param_group in optim.param_groups:
            param_group['lr'] = lr

        optim.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits.reshape(-1, model.config.vocab_size), y.reshape(-1))
        loss.backward()

        # gradient clipping (optional)
        if grad_clip is not None and grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optim.step()
        loss_history.append(loss.item())

        progress_bar.set_postfix(loss=f'{loss.item():.4f}', lr=f'{lr:.2e}')
        if (itr+1)%config['eval_interval']==0 or (itr+1)==max_iters:
            res = estimate_loss(model, data, batch_size, block_size, config['eval_iters'], device)
            tqdm.write(f"iter {(itr+1):6d} | train loss: {float(res['train']):.4f} | val loss: {float(res['validation']):.4f}")

            if float(res['validation']) < best_loss:
                best_loss = float(res['validation'])
                best_itr = itr
                save_checkpoint(output_cnfg['best_iter_checkpoint'], model, optim, itr, best_loss)
            # else:
            #     patience_counter += 1
            #     if patience_counter>=patience:
            #         print('Trainig has stopped. (early stopping triggered)')
            #         break

    save_checkpoint(output_cnfg['last_iter_checkpoint'], model, optim, itr, best_loss)
    return {
        'total_iters': max_iters,
        'best_iter': best_itr,
        'best_loss': best_loss,
    }, loss_history
