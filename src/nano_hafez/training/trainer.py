import yaml
import torch as pt
import numpy as np
from torch import nn
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup # we're not using transformers lib anymore, what to do instead? do we even need a warmup? probably not.



def train_transformer(
        model: nn.Module,
        # well, we don't have data loaders. data is in data/tokenized/*.bin and there's a vocab.json beside it. how to get it here? idk
        train_dl: pt.utils.data.DataLoader,
        val_dl: pt.utils.data.DataLoader,
        # well, these hyperparams below are all in the config now, should we pass them like this or as one dict?
        epochs,
        LR,
        finetune_LR,
        mode, # we don't have this anymore 
        threshold, # we don't have this rn (it's for early stoping), we might need it but it should be optional because we're currently using two split system for dataset.
        patience, # we don't have this rn (it's for early stoping), we might need it but it should be optional because we're currently using two split system for dataset.
        save_callback, # we don't have this rn (it's for early stoping), we might need it but it should be optional because we're currently using two split system for dataset.
        logger, # we don't have this rn, we're probably going to need it though
        device
    ) -> None:
    
    best_metric = float('-inf')
    patience_counter = 0
    model.to(device=device)

    # i think criterion and optimizer should be in config too. how should it be?
    # and scheduler, maybe, if we need it. do we need it?
    if mode=='feature-extract':
        optim = pt.optim.Adam(model.head.parameters(), lr=LR)
        criterion = nn.BCEWithLogitsLoss()
        scheduler = None
    
    elif mode=='fine-tune':
        model.freeze_encoder()
        optim = pt.optim.AdamW([
            {"params": model.encoder.parameters(), "lr": finetune_LR},
            {"params": model.head.parameters(), "lr": LR}
        ])
        criterion = nn.BCEWithLogitsLoss()

        # I used a warmup for gradual increase of LR in case of fine tuning
        num_training_steps = epochs * len(train_dl)
        num_warmup_steps = int(0.1 * num_training_steps)    # 10% of training steps were warmup 
        scheduler = get_linear_schedule_with_warmup(
            optim,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
    
    else:
        logger.error(f'ValueError: undefined mode: {mode}')
        raise ValueError(f'undefined mode: {mode}')

    for epoch in range(epochs):
        model.train()
        total_epoch_loss = 0
        progress_bar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{epochs}", leave=True)

        # used to unfreezed it at epoch 3
        # this policy is called "progressive unfreezing", I think :)
        # we probably don't need this neither, do we?
        if mode=='fine-tune' and epoch==2:
            model.unfreeze_encoder()

        for batch in progress_bar:
            # we don't need to mask it probably, the model does it by itself
            x = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            y = batch["labels"].to(device)

            logit = model(x, mask)
            loss = criterion(logit, y.float())
            optim.zero_grad()
            loss.backward()
            optim.step()
            if scheduler:
                scheduler.step()

            # printing and loginig some stuff here
            total_epoch_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())
        avg_epoch_loss = total_epoch_loss / len(train_dl)
        metrics = validation(model, val_dl, criterion, threshold, device)
        print(f'epoch {epoch+1} | train_loss: {avg_epoch_loss:.4f} | validation_loss: {metrics["val-loss"]:.4f} | f1 score: {metrics["f1-micro"]}')
        logger.info(f'\nepoch {epoch+1} | train_loss: {avg_epoch_loss:.4f} | validation_loss: {metrics["val-loss"]:.4f}')
        logger.info("Metrics:\n" + yaml.dump(metrics, sort_keys=False))

        # I used to save the best model here like this, with early stopping
        # the scipt itself saved the last epoch model after the training
        # if val_loss < best_loss: (basicly)
        if metrics['f1-micro'] > best_metric:
            best_metric = metrics['f1-micro']
            patience_counter = 0
            save_callback(model.state_dict())
        else:
            patience_counter += 1
            logger.warning('Metrics on Validation dataset did not improved during this epoch of training.\n')
            if patience_counter>=patience:
                print('Trainig has stopped. (early stopping triggered)')
                logger.info('Early stopping triggered.')
                break
