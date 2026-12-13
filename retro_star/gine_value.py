"""
Pure-PyTorch GINE (Graph Isomorphism Network with Edge Features) Value Network.

Replaces Morgan Fingerprint ValueMLP while preserving the exact output semantics:
  - Input:  Batched molecular graph dictionary (or single SMILES via predict_smiles)
  - Output: Strictly positive scalar cost-to-go estimate V(m) = softplus(logit) > 0
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from retro_star.graph_utils import (
    ATOM_FEAT_DIM,
    BOND_FEAT_DIM,
    batch_graphs,
    cached_smiles_to_graph,
)


def scatter_sum_2d(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """
    Pure-PyTorch deterministic scatter_add along dim=0 for 2D tensors.
    src:      [E, D]
    index:    [E] with values in [0, dim_size - 1]
    returns:  [dim_size, D]
    """
    out = torch.zeros((dim_size, src.size(1)), dtype=src.dtype, device=src.device)
    if src.numel() == 0:
        return out
    idx_expanded = index.unsqueeze(1).expand(-1, src.size(1))
    out.scatter_add_(0, idx_expanded, src)
    return out


class GINEConvLayer(nn.Module):
    """
    GINE Convolution Layer (Hu et al., 2020):
      h_v^{(k)} = MLP^{(k)}( (1 + eps^{(k)}) * h_v^{(k-1)} + sum_{u in N(v)} ReLU(h_u^{(k-1)} + e_{u,v}^{(k)}) )
    """

    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.1,
        eps_trainable: bool = True,
    ):
        super().__init__()
        self.edge_encoder = nn.Linear(hidden_dim, hidden_dim)
        if eps_trainable:
            self.eps = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer("eps", torch.zeros(1))

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        x:          [N, hidden_dim]
        edge_index: [2, E] (row 0 = source u, row 1 = target v)
        edge_emb:   [E, hidden_dim]
        """
        num_nodes = x.size(0)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            e_proj = self.edge_encoder(edge_emb)
            messages = F.relu(x[src] + e_proj)
            agg = scatter_sum_2d(messages, dst, dim_size=num_nodes)
        else:
            agg = torch.zeros_like(x)

        out = (1.0 + self.eps) * x + agg
        out = self.mlp(out)
        return out


class GINEValueNet(nn.Module):
    """
    GINE-based Retrosynthesis Value Network.

    Outputs strictly positive scalar cost-to-go estimates via F.softplus,
    matching the original Retro* ValueMLP output range and semantics.
    """

    def __init__(
        self,
        node_in_dim: int = ATOM_FEAT_DIM,
        edge_in_dim: int = BOND_FEAT_DIM,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.1,
        pooling: str = "sum_mean",
        eps_trainable: bool = True,
        residual: bool = True,
    ):
        super().__init__()
        if pooling not in ("sum", "mean", "sum_mean"):
            raise ValueError(f"Unsupported pooling '{pooling}'. Expected 'sum', 'mean', or 'sum_mean'.")

        self.node_in_dim = node_in_dim
        self.edge_in_dim = edge_in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.pooling = pooling
        self.eps_trainable = eps_trainable
        self.residual = residual

        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.convs = nn.ModuleList(
            [
                GINEConvLayer(
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                    eps_trainable=eps_trainable,
                )
                for _ in range(num_layers)
            ]
        )

        readout_in_dim = hidden_dim * 2 if pooling == "sum_mean" else hidden_dim
        self.head = nn.Sequential(
            nn.Linear(readout_in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _pool(self, h: torch.Tensor, batch: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Pool node embeddings [N, D] into graph embeddings [B, D_out]."""
        sum_pool = scatter_sum_2d(h, batch, dim_size=batch_size)
        if self.pooling == "sum":
            return sum_pool

        counts = scatter_sum_2d(
            torch.ones((h.size(0), 1), dtype=h.dtype, device=h.device),
            batch,
            dim_size=batch_size,
        ).clamp(min=1.0)
        mean_pool = sum_pool / counts

        if self.pooling == "mean":
            return mean_pool
        return torch.cat([sum_pool, mean_pool], dim=-1)

    def forward(self, graph_batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass on a collated graph batch.

        Returns:
          values: FloatTensor of shape [B, 1], strictly positive via F.softplus.
        """
        x = graph_batch["x"]
        edge_index = graph_batch["edge_index"]
        edge_attr = graph_batch["edge_attr"]
        batch = graph_batch["batch"]
        batch_size = int(graph_batch["batch_size"])

        h = self.node_encoder(x)
        e = self.edge_encoder(edge_attr) if edge_attr.numel() > 0 else torch.zeros(
            (0, self.hidden_dim), dtype=x.dtype, device=x.device
        )

        for conv in self.convs:
            h_next = conv(h, edge_index, e)
            h_next = F.relu(h_next)
            if self.residual:
                h = h + h_next
            else:
                h = h_next

        g_emb = self._pool(h, batch, batch_size)
        logits = self.head(g_emb)
        # Original Retro* non-negative value transformation:
        values = F.softplus(logits)
        return values

    @torch.no_grad()
    def predict_smiles(self, smiles: str, device: torch.device) -> float:
        """
        Single-molecule inference helper matching Retro*'s value_fn(mol_smiles) -> float API.
        """
        g = cached_smiles_to_graph(smiles)
        if g is None:
            return 0.0
        batched = batch_graphs([g])
        batched_gpu = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batched.items()
        }
        val = self.forward(batched_gpu)
        return float(val.squeeze().item())

    def get_architecture_config(self) -> Dict:
        return {
            "node_in_dim": self.node_in_dim,
            "edge_in_dim": self.edge_in_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "pooling": self.pooling,
            "eps_trainable": self.eps_trainable,
            "residual": self.residual,
        }


def save_gine_checkpoint(
    filepath: str,
    model: GINEValueNet,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[object] = None,
    epoch: int = 0,
    best_val_loss: float = float("inf"),
    extra_config: Optional[Dict] = None,
) -> None:
    """Save GINE model weights, architecture metadata, and training state."""
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model.get_architecture_config(),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "extra_config": extra_config or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, filepath)


def load_gine_model(
    filepath: str,
    device: torch.device,
    override_config: Optional[Dict] = None,
) -> Tuple[GINEValueNet, Dict]:
    """
    Load a trained GINEValueNet from checkpoint onto `device`.
    Supports both full checkpoint dicts and raw state_dicts.
    """
    ckpt = torch.load(filepath, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        cfg = dict(ckpt.get("model_config", {}))
        if override_config:
            cfg.update(override_config)
        model = GINEValueNet(**cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        return model, ckpt
    else:
        cfg = override_config or {}
        model = GINEValueNet(**cfg).to(device)
        model.load_state_dict(ckpt)
        return model, {"epoch": 0, "best_val_loss": float("inf")}