"""
Training Pipeline for the GINE Value Network in Retro*.

Preserves the exact original Retro* training objective:
  L_total = L_pos + neg_weight * L_neg
  where:
    L_pos = MSE( V_hat(m), y_m )
    L_neg = mean( relu( y_m + margin - (c(R^-) + sum_j mask_j * V_hat(r_j)) ) ** p )
"""

import argparse
import csv
import os
import random
import shutil
import time
from datetime import datetime
from itertools import cycle
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from retro_star.gine_dataset import build_gine_dataloaders
from retro_star.gine_value import GINEValueNet, load_gine_model, save_gine_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_graph_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


def compute_retro_star_loss(
    model: GINEValueNet,
    pos_batch: Tuple[Dict[str, torch.Tensor], torch.Tensor],
    neg_batch: Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor],
    device: torch.device,
    margin: float = 4.0,
    hinge_power: int = 2,
    neg_weight: float = 1.0,
) -> Tuple[torch.Tensor, float, float]:
    """
    Compute exact Retro* Value Network loss:
      1. Positive term: MSE between predicted V(m) and target y_m.
      2. Negative term: Hinge loss enforcing c(R^-) + sum_j mask_j * V(r_j) >= y_m + margin.
    """
    pos_graphs, pos_targets = pos_batch
    pos_graphs = move_graph_batch_to_device(pos_graphs, device)
    pos_targets = pos_targets.to(device, non_blocking=True)  # [B_pos, 1]

    pos_preds = model(pos_graphs)  # [B_pos, 1]
    loss_pos = F.mse_loss(pos_preds, pos_targets)

    parent_targets, rxn_costs, reactant_graphs, reactant_masks = neg_batch
    parent_targets = parent_targets.to(device, non_blocking=True)    # [B_neg, 1]
    rxn_costs = rxn_costs.to(device, non_blocking=True)              # [B_neg, 1]
    reactant_masks = reactant_masks.to(device, non_blocking=True)    # [B_neg, K]
    reactant_graphs = move_graph_batch_to_device(reactant_graphs, device)

    B_neg, K = reactant_masks.shape
    reactant_vals = model(reactant_graphs).view(B_neg, K)            # [B_neg, K]
    masked_reactant_sum = (reactant_vals * reactant_masks).sum(dim=1, keepdim=True)  # [B_neg, 1]
    neg_rxn_est = rxn_costs + masked_reactant_sum                    # [B_neg, 1]

    hinge_violation = F.relu(parent_targets + margin - neg_rxn_est)
    if hinge_power == 2:
        loss_neg = hinge_violation.pow(2).mean()
    else:
        loss_neg = hinge_violation.mean()

    total_loss = loss_pos + neg_weight * loss_neg
    return total_loss, float(loss_pos.item()), float(loss_neg.item())


@torch.no_grad()
def evaluate_epoch(
    model: GINEValueNet,
    pos_loader,
    neg_loader,
    device: torch.device,
    margin: float,
    hinge_power: int,
    neg_weight: float,
) -> Tuple[float, float, float]:
    model.eval()
    total_loss_sum = 0.0
    pos_loss_sum = 0.0
    neg_loss_sum = 0.0
    steps = 0

    neg_iter = cycle(neg_loader)
    for pos_batch in pos_loader:
        neg_batch = next(neg_iter)
        loss, l_pos, l_neg = compute_retro_star_loss(
            model=model,
            pos_batch=pos_batch,
            neg_batch=neg_batch,
            device=device,
            margin=margin,
            hinge_power=hinge_power,
            neg_weight=neg_weight,
        )
        total_loss_sum += float(loss.item())
        pos_loss_sum += l_pos
        neg_loss_sum += l_neg
        steps += 1

    denom = max(steps, 1)
    return total_loss_sum / denom, pos_loss_sum / denom, neg_loss_sum / denom


def main():
    parser = argparse.ArgumentParser(description="Train GINE Value Network for Retro*")
    parser.add_argument("--config", type=str, default="configs/gine_default.yaml")
    parser.add_argument("--run_dir", type=str, default=None, help="Explicit output directory for this run")
    parser.add_argument("--resume", type=str, default=None, help="Path to last_gine.pt to resume training")
    parser.add_argument("--processed_dir", type=str, default=None, help="Override processed_dir")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["experiment"]["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train GINE] Using device: {device}")

    # Create non-overlapping run directory under /kaggle/working/retro_star_experiments/
    if args.resume:
        run_dir = os.path.dirname(os.path.abspath(args.resume))
    elif args.run_dir:
        run_dir = args.run_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{cfg['experiment']['name']}_{timestamp}"
        run_dir = os.path.join(cfg["experiment"]["output_root"], run_name)

    os.makedirs(run_dir, exist_ok=True)
    shutil.copy2(args.config, os.path.join(run_dir, "config.yaml"))

    processed_dir = args.processed_dir or cfg["paths"]["processed_dir"]
    train_pt = os.path.join(processed_dir, "train_gine.pt")
    val_pt = os.path.join(processed_dir, "val_gine.pt")

    train_cfg = cfg["training"]
    max_reactants = int(cfg["preprocessing"]["max_reactants"])

    train_pos_loader, train_neg_loader, _ = build_gine_dataloaders(
        pt_path=train_pt,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(train_cfg["num_workers"]),
        max_reactants=max_reactants,
    )
    val_pos_loader, val_neg_loader, _ = build_gine_dataloaders(
        pt_path=val_pt,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(train_cfg["num_workers"]),
        max_reactants=max_reactants,
    )

    m_cfg = cfg["model"]
    model = GINEValueNet(
        node_in_dim=int(m_cfg["node_in_dim"]),
        edge_in_dim=int(m_cfg["edge_in_dim"]),
        hidden_dim=int(m_cfg["hidden_dim"]),
        num_layers=int(m_cfg["num_layers"]),
        dropout=float(m_cfg["dropout"]),
        pooling=str(m_cfg["pooling"]),
        eps_trainable=bool(m_cfg["eps_trainable"]),
        residual=bool(m_cfg["residual"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    sched_cfg = train_cfg["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(sched_cfg["factor"]),
        patience=int(sched_cfg["patience"]),
        min_lr=float(sched_cfg["min_lr"]),
    )

    start_epoch = 1
    best_val_loss = float("inf")

    if args.resume and os.path.exists(args.resume):
        print(f"[Train GINE] Resuming from checkpoint: {args.resume}")
        model, ckpt = load_gine_model(args.resume, device=device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
        )
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"[Train GINE] Resumed at epoch {start_epoch} (best_val_loss={best_val_loss:.6f})")

    history_path = os.path.join(run_dir, "training_history.csv")
    write_header = not os.path.exists(history_path) or start_epoch == 1
    if write_header:
        with open(history_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "epoch",
                    "train_total_loss",
                    "train_pos_mse",
                    "train_neg_hinge",
                    "val_total_loss",
                    "val_pos_mse",
                    "val_neg_hinge",
                    "lr",
                    "epoch_seconds",
                ]
            )

    best_ckpt_path = os.path.join(run_dir, "best_gine.pt")
    last_ckpt_path = os.path.join(run_dir, "last_gine.pt")

    epochs = int(train_cfg["epochs"])
    margin = float(train_cfg["margin"])
    hinge_power = int(train_cfg["hinge_power"])
    neg_weight = float(train_cfg["neg_weight"])
    grad_clip = float(train_cfg["grad_clip"])
    save_every = int(train_cfg["save_every_epochs"])

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        train_total_sum = 0.0
        train_pos_sum = 0.0
        train_neg_sum = 0.0
        steps = 0

        neg_iter = cycle(train_neg_loader)
        for pos_batch in train_pos_loader:
            neg_batch = next(neg_iter)
            optimizer.zero_grad(set_to_none=True)

            loss, l_pos, l_neg = compute_retro_star_loss(
                model=model,
                pos_batch=pos_batch,
                neg_batch=neg_batch,
                device=device,
                margin=margin,
                hinge_power=hinge_power,
                neg_weight=neg_weight,
            )
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            train_total_sum += float(loss.item())
            train_pos_sum += l_pos
            train_neg_sum += l_neg
            steps += 1

        denom = max(steps, 1)
        train_total = train_total_sum / denom
        train_pos = train_pos_sum / denom
        train_neg = train_neg_sum / denom

        val_total, val_pos, val_neg = evaluate_epoch(
            model=model,
            pos_loader=val_pos_loader,
            neg_loader=val_neg_loader,
            device=device,
            margin=margin,
            hinge_power=hinge_power,
            neg_weight=neg_weight,
        )

        scheduler.step(val_total)
        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"Train Loss: {train_total:.4f} (MSE: {train_pos:.4f}, Hinge: {train_neg:.4f}) | "
            f"Val Loss: {val_total:.4f} (MSE: {val_pos:.4f}, Hinge: {val_neg:.4f}) | "
            f"LR: {current_lr:.2e} | Time: {elapsed:.1f}s"
        )

        with open(history_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    f"{train_total:.6f}",
                    f"{train_pos:.6f}",
                    f"{train_neg:.6f}",
                    f"{val_total:.6f}",
                    f"{val_pos:.6f}",
                    f"{val_neg:.6f}",
                    f"{current_lr:.8f}",
                    f"{elapsed:.2f}",
                ]
            )

        is_best = val_total < best_val_loss
        if is_best:
            best_val_loss = val_total
            save_gine_checkpoint(
                filepath=best_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_loss=best_val_loss,
                extra_config=cfg,
            )
            print(f"  -> New best model saved to {best_ckpt_path} (val_loss={best_val_loss:.6f})")

        # Save last_gine.pt every epoch (or periodic milestone) for safe Kaggle resume
        save_gine_checkpoint(
            filepath=last_ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_loss=best_val_loss,
            extra_config=cfg,
        )
        if save_every > 0 and epoch % save_every == 0:
            periodic_path = os.path.join(run_dir, f"checkpoint_epoch_{epoch:03d}.pt")
            save_gine_checkpoint(
                filepath=periodic_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_loss=best_val_loss,
                extra_config=cfg,
            )

    print(f"\nTraining complete. Best validation loss: {best_val_loss:.6f}")
    print(f"All artifacts saved in: {run_dir}")


if __name__ == "__main__":
    main()