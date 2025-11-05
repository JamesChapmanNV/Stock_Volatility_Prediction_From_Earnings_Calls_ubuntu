# training_utils.py
from __future__ import annotations
import os
os.environ["WANDB_SILENT"] = "true"

import pandas as pd
import numpy as np
import random
import math
import gc
from typing import Optional
from pathlib import Path
from tqdm import tqdm
import wandb
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from dataclasses import asdict

from volatility_models import device

random.seed(777)
np.random.seed(777)
torch.manual_seed(777)
torch.cuda.manual_seed_all(777)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
#torch.use_deterministic_algorithms(True, warn_only=True)

def get_model(name: str, emb_dimensions: int, max_sent_length: int, model_config: dict) -> torch.nn.Module:
    if name == 'RTransformer':
        from volatility_models import RTransformer
        return RTransformer(emb=emb_dimensions, seq_length=max_sent_length)
    elif name == 'DualTowerContrastive':
        from volatility_models import DualTowerContrastive
        return DualTowerContrastive(emb=emb_dimensions, seq_length=max_sent_length, **model_config)
    else:
        raise ValueError(f"Unknown model name: {name}")


class WandbTracker:
    def __init__(self, run_name: str, config: Optional[dict] = None, group: Optional[str] = None, disabled: bool = False):
        self.enabled = not disabled
        self.run = None
        if self.enabled:
            self.run = wandb.init(
                project="Stock_Volatility_Prediction_From_Earnings_Calls",
                name=run_name, group=group, config=config,
                reinit=True,
                settings=wandb.Settings(
                    silent=True,
                    init_timeout=120,
                ) # import os os.environ.setdefault("WANDB_DISABLE_PYTHON_PACKAGES", "1")
            )
    def log(self, metrics: dict, step: int | None = None):
        if self.enabled:
            wandb.log(metrics, step=step)
    def log_table(self, name: str, rows: list[dict]):
        if self.enabled:
            wandb.log({name: wandb.Table(dataframe=pd.DataFrame(rows))})
    def finish(self):
        if self.enabled:
            wandb.finish()


###############################################################################
# DATASET for training
#################################################################################
class EarningsDataset(torch.utils.data.Dataset):
    def __init__(self, embeddings, labels, labels_b, embeddings_mask=None):
        self.embeddings = embeddings
        self.labels = labels
        self.labels_b = labels_b
        self.embeddings_mask = embeddings_mask

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return (torch.from_numpy(self.embeddings[idx]),
                torch.from_numpy(self.labels[idx]),
                torch.from_numpy(self.labels_b[idx]),
                torch.from_numpy(self.embeddings_mask[idx]) if self.embeddings_mask is not None else None)

def load_split(root: Path, split: str, n_days: str):
    features   = np.load(root / f"{split}_features.npy", allow_pickle=True)
    targets    = np.load(root / f"{split}_targets_{n_days}.npy")
    sec_targets = np.load(root / f"{split}_secondary_targets_{n_days}.npy")
    # replace -inf coming from log(0)
    sec_targets[np.isneginf(sec_targets)] = 0.0
    return features, targets, sec_targets

def get_data(
    data_directory: str | Path,
    n_days: str,
    batch_size: int,
    is_testing: bool,
    use_scaler: bool = True
):
    root = Path("data") / data_directory
    ###############################################################
    # load splits 
    ###############################################################
    train_features, train_targets, train_sec = load_split(root, "train", n_days)
    val_features,   val_targets,   val_sec   = load_split(root, "val",   n_days)
    test_features,  test_targets,  test_sec  = load_split(root, "test",  n_days)
    ###############################################################
    # optionally merge train + val -> train 
    ###############################################################
    if is_testing:
        train_features = np.concatenate((train_features, val_features), axis=0)
        train_targets  = np.concatenate((train_targets,  val_targets),  axis=0)
        train_sec      = np.concatenate((train_sec,      val_sec),      axis=0)
    ###############################################################
    # scaling 
    ###############################################################
    target_scaler = None
    if use_scaler:
        ###############################################################
        # features
        ###############################################################
        # helpers
        def get_mask(x, eps=1e-8):
            # Find where there is (no) zero padding
            return (np.abs(x).sum(axis=-1) == 0) #> eps)

        def apply_scaler(x, scaler, phase, eps=1e-8):
            mask    = get_mask(x, eps)
            x       = x.astype(np.float32, copy=True)
            x[mask] = scaler.transform(x[mask]).astype(np.float32)
            return x, mask

        # FIT StandardScaler to the non-zero sentences
        # Finds the mean and standard deviation of the embeddings (excluding the zero-padded ones)
        feat_scaler = StandardScaler()
        mask = get_mask(train_features)
        valid = train_features[mask]
        feat_scaler.fit(valid) 

        # Transform all splits
        train_features, train_mask = apply_scaler(train_features, feat_scaler, 'train')
        val_features, val_mask = apply_scaler(val_features, feat_scaler, 'val')
        test_features, test_mask = apply_scaler(test_features, feat_scaler, 'test')
        # Primary targets
        target_scaler = StandardScaler()
        train_targets = target_scaler.fit_transform(train_targets.reshape(-1, 1))#.reshape(train_targets.shape)
        val_targets   = target_scaler.transform(val_targets.reshape(-1, 1))#.reshape(val_targets.shape)
        test_targets  = target_scaler.transform(test_targets.reshape(-1, 1))#.reshape(test_targets.shape)
        # secondary targets
        sec_scaler = StandardScaler()
        train_sec = sec_scaler.fit_transform(train_sec.reshape(-1, 1))#.reshape(train_sec.shape)
        val_sec   = sec_scaler.transform(val_sec.reshape(-1, 1))#.reshape(val_sec.shape)
        test_sec  = sec_scaler.transform(test_sec.reshape(-1, 1))#.reshape(test_sec.shape)
    ###############################################################
    # Dataset & DataLoader
    ###############################################################
    training_set = EarningsDataset(train_features, train_targets, train_sec, train_mask)
    val_set      = EarningsDataset(val_features,   val_targets,   val_sec,   val_mask)
    test_set     = EarningsDataset(test_features,  test_targets,  test_sec,  test_mask)

    trainloader = torch.utils.data.DataLoader(training_set, batch_size=batch_size,
                                              shuffle=True,  num_workers=8, pin_memory=True)
    valloader   = torch.utils.data.DataLoader(val_set,      batch_size=len(val_set),
                                              shuffle=False, num_workers=8, pin_memory=True)
    testloader  = torch.utils.data.DataLoader(test_set,     batch_size=len(test_set),
                                              shuffle=False, num_workers=8, pin_memory=True)
    # ([batch_size, max_sent_length, num_features])
    max_sent_length = train_features.shape[1]
    emb_dimensions = train_features.shape[2]
    return trainloader, valloader, testloader, max_sent_length, emb_dimensions, target_scaler

###############################################################
# training loop
# this training loop is reused for validation and testing
###############################################################


def train_model(model_name       : str, 
                n_days           : str, 
                embedding_dir    : str,
                alpha            : float,
                beta             : float,
                trainloader      : torch.utils.data.DataLoader,
                testloader       : torch.utils.data.DataLoader,
                max_sent_length  : int,
                emb_dimensions   : int,
                run_name         : str,
                target_scaler    : StandardScaler,
                batch_size       : int,
                num_epochs       : int,
                model_config     : dict,
                train_cfg   # TrainingConfig
                ):
    tracker = WandbTracker(run_name=f"{run_name}_{alpha}", 
                            group=run_name,
                            config={"model_name"    : model_name,
                                    "n_days"        : n_days,
                                    "embedding_dir" : embedding_dir,
                                    "alpha"         : alpha,
                                    "beta"          : beta,
                                    "run_name"      : run_name,
                                    "batch_size"    : batch_size,
                                    **model_config,
                                    **asdict(train_cfg)
    })
    # from dataset scaler (standard scaler)
    std            = torch.as_tensor(target_scaler.scale_[0], device=device, dtype=torch.float32)
    mean           = torch.as_tensor(target_scaler.mean_[0],  device=device, dtype=torch.float32)
    # Create new model
    model           = get_model(model_name, emb_dimensions, max_sent_length, model_config).to(device)
    # Create new optimizer
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    # Create new lr scheduler
    total_steps     = len(trainloader) * num_epochs
    warmup_steps    = int(train_cfg.warmup_fraction * total_steps)
    min_lr_ratio    = 0.05
    def lr_lambda(step: int):
        if step < warmup_steps: # Linear 0.0->lr
            return (step + 1) / warmup_steps
        # Cosine decay lr-> min_lr_ratio
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    # Train
    ema_of_mse_loss         = None # Target loss moving average for smoothing
    ema_of_con_loss         = None # Contrastive loss moving average for smoothing
    best_metric             = float("inf")
    epochs_no_improve       = 0
    test_epoch_loss_history =  [] # keep track of the loss for the current Alpha value
    for epoch in range(num_epochs):
        ###############################################################
         # alpha_t and beta_t
         ###############################################################
        prog = epoch / max(1, num_epochs - 1)
        if train_cfg.schedule_alpha:
            if train_cfg.alpha_schedule == "linear":
                alpha_t = alpha + (1.0 - alpha) * prog
            elif train_cfg.alpha_schedule == "poly":
                alpha_t = alpha + (1.0 - alpha) * (prog ** train_cfg.alpha_k)
            elif train_cfg.alpha_schedule == "exp":
                alpha_t = 1.0 - (1.0 - alpha) * math.exp(-5.0 * prog)
            else:
                alpha_t = alpha
        else:
            alpha_t = alpha
        # beta_t
        if train_cfg.schedule_beta:
            beta_t = train_cfg.beta_start + (beta - train_cfg.beta_start) * prog
        else:
            beta_t = beta
        if epoch < train_cfg.contrastive_warmup_epochs:
            beta_t = 0.0
        if train_cfg.beta_decay_to_zero and prog >= train_cfg.beta_decay_start_frac:
            tail = (prog - train_cfg.beta_decay_start_frac) / max(1e-6, 1.0 - train_cfg.beta_decay_start_frac)
            beta_t = beta_t * (1.0 - tail)  # linear decay to 0

        model.train()
        train_epoch_loss_total = 0.0
        for batch_idx, (inputs, labels, labels_b, mask) in enumerate(trainloader): #training data
            inputs   = inputs.to(device, dtype=torch.float32, non_blocking=True)
            labels   = labels.to(device, dtype=torch.float32, non_blocking=True).squeeze(-1)
            labels_b = labels_b.to(device, dtype=torch.float32, non_blocking=True).squeeze(-1)
            mask     =  mask.to(device, dtype=torch.bool, non_blocking=True)
            out_a, out_b, contrast_loss = model(inputs, mask)
            out_a    = out_a.squeeze(-1)
            out_b    = out_b.squeeze(-1)

            ###############################################################
            # COMPUTE LOSS 
            ###############################################################
            if train_cfg.primary_loss_type.lower() == "huber":
                loss_a = F.smooth_l1_loss(out_a, labels, beta=train_cfg.huber_delta)
            else:
                loss_a = F.mse_loss(out_a, labels)
            loss_b = F.mse_loss(out_b, labels_b)
            # contrast_scale uses ema_of_mse_loss & ema_of_con_loss
            contrast_scale = 1.0
            if train_cfg.use_contrastive_ema_scale and train_cfg.loss_type == 'Contrastive':
                with torch.no_grad():
                    mse_ref = 0.5 * (loss_a + loss_b)
                    ema_of_mse_loss = mse_ref.item() if ema_of_mse_loss is None else (train_cfg.ema_momentum * ema_of_mse_loss + (1 - train_cfg.ema_momentum) * mse_ref.item())
                    if contrast_loss is not None:
                        ema_of_con_loss = contrast_loss.item() if ema_of_con_loss is None else (train_cfg.ema_momentum * ema_of_con_loss + (1 - train_cfg.ema_momentum) * contrast_loss.item())
                if (ema_of_con_loss is not None) and (ema_of_con_loss > 0.0):
                    contrast_scale = (ema_of_mse_loss + 1e-8) / (ema_of_con_loss + 1e-8)
            contrast_scale = float(max(0.1, min(10.0, contrast_scale)))
            # loss for learning
            if train_cfg.loss_type == 'MSE':
                loss = alpha_t * loss_a + (1 - alpha_t) * loss_b
            elif train_cfg.loss_type == 'Contrastive':
                loss = beta_t * (contrast_scale * contrast_loss) \
                            + (1 - beta_t) * (alpha_t * loss_a + (1 - alpha_t) * loss_b)
            else:
                raise ValueError(f"Unknown loss_type: {train_cfg.loss_type}")
            ###############################################################
            # Learn & Log
            ###############################################################
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_cfg.max_norm)
            opt.step()
            scheduler.step()
            # Volatility MSE of training
            with torch.no_grad():
                out_a_unscaled  = out_a * std + mean
                labels_unscaled = labels * std + mean
                train_epoch_loss_total += F.mse_loss(out_a_unscaled, labels_unscaled, reduction="sum").item()
            tracker.log({
                "alpha_t"      : float(alpha_t), 
                "beta_t"       : float(beta_t),
                "epoch"        : epoch + 1,
                "batch_idx"    : batch_idx,
                "learning_rate": float(opt.param_groups[0]["lr"]),
                "loss_a"       : float(loss_a.item()),
                "loss_b"       : float(loss_b.item()),
                "loss"         : float(loss.item()),
                "contrastive_loss": float(contrast_loss.item()) if contrast_loss is not None else 0.0,
                "contrast_scale"  : float(contrast_scale),
                "ema_of_mse_loss" : float(ema_of_mse_loss if ema_of_mse_loss is not None else 0.0),
                "ema_of_con_loss" : float(ema_of_con_loss if ema_of_con_loss is not None else 0.0),
            })
        # Training, for this epoch, is done
        train_epoch_loss_avg = train_epoch_loss_total / len(trainloader.dataset)
        ###############################################################
        # EVALUATION - using validation set or test set
        ###############################################################
        model.eval()
        test_epoch_loss_total = 0.0
        with torch.no_grad():
            for batch_idx, (inputs, labels, labels_b, mask) in enumerate(testloader):
                inputs = inputs.to(device, dtype=torch.float32, non_blocking=True)
                labels = labels.to(device, dtype=torch.float32, non_blocking=True).squeeze(-1)
                mask   = None if mask is None else mask.to(device, non_blocking=True)
                out_a, _, _ = model(inputs, mask)
                out_a = out_a.squeeze(-1)

                out_a_unscaled  = out_a * std + mean
                labels_unscaled = labels * std + mean
                test_epoch_loss_total += F.mse_loss(out_a_unscaled, labels_unscaled, reduction="sum").item()
        test_epoch_loss_avg = test_epoch_loss_total / len(testloader.dataset)
        test_epoch_loss_history.append({"epoch": epoch + 1, "loss": test_epoch_loss_avg})
        tracker.log({
            "epoch": epoch + 1,
            "train_epoch_loss_avg": float(train_epoch_loss_avg),
            "test_epoch_loss_avg":  float(test_epoch_loss_avg),
        })
        ###############################################################
        # Early stopping (epochs_no_improve)- based on test_epoch_loss_avg
        ###############################################################
        if train_cfg.early_stop and epoch > train_cfg.early_stop_min_epochs:
            if best_metric - test_epoch_loss_avg > train_cfg.early_stop_min_delta:
                best_metric = test_epoch_loss_avg
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= train_cfg.early_stop_patience:
                    tracker.log({"early_stop_epoch": epoch + 1})
                    break
    min_loss       = min(test_epoch_loss_history, key=lambda x: x['loss'])['loss']
    min_loss_epoch = min(test_epoch_loss_history, key=lambda x: x['loss'])['epoch']
    tracker.finish()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return min_loss_epoch, min_loss










