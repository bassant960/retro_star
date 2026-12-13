"""
Dataset and Custom Graph Collation for GINE Value Network Training.

Preserves the exact Retro* training data semantics:
  1. Positive dataset:
       (product_smiles, target_value y_m)
  2. Negative reaction dataset:
       (parent_target_value y_m, reaction_cost c(R^-), reactant_smiles_list, reactant_masks)
     where reactant_masks[j] == 1.0 if reactant j is a non-building-block requiring synthesis,
     and 0.0 if reactant j is a commercially available building block or padding.
"""

from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from retro_star.graph_utils import batch_graphs, make_dummy_graph, smiles_to_graph


class GraphCache:
    """In-memory SMILES -> Graph dictionary cache built once at dataset startup."""

    def __init__(self, unique_smiles: List[str]):
        self.cache: Dict[str, Dict[str, torch.Tensor]] = {}
        self.dummy = make_dummy_graph()
        failed = 0
        for smi in unique_smiles:
            if smi and smi not in self.cache:
                g = smiles_to_graph(smi)
                if g is not None:
                    self.cache[smi] = g
                else:
                    failed += 1
        if failed > 0:
            print(f"[GraphCache] Warning: {failed} SMILES failed RDKit parsing and fell back to dummy graph.")

    def get(self, smi: str) -> Dict[str, torch.Tensor]:
        if not smi:
            return self.dummy
        return self.cache.get(smi, self.dummy)


class PositiveMolDataset(Dataset):
    """Dataset of expert route molecules and their cumulative cost-to-go targets."""

    def __init__(self, records: List[Dict[str, Any]], graph_cache: GraphCache):
        self.records = records
        self.graph_cache = graph_cache

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], float]:
        rec = self.records[idx]
        g = self.graph_cache.get(rec["smiles"])
        target = float(rec["target_value"])
        return g, target


def collate_positive_batch(
    batch: List[Tuple[Dict[str, torch.Tensor], float]]
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    graphs = [item[0] for item in batch]
    targets = torch.tensor([item[1] for item in batch], dtype=torch.float32).unsqueeze(1)  # [B, 1]
    batched_graph = batch_graphs(graphs)
    return batched_graph, targets


class NegativeReactionDataset(Dataset):
    """
    Dataset of negative (non-expert) candidate reactions sampled from the 1-step model.
    Each record contains:
      - parent_target: float y_m (expert cost-to-go of the product molecule m)
      - reaction_cost: float c(R^-) = -log P(R^-)
      - reactants:     List[str] of length max_reactants (padded with "")
      - masks:         List[float] of length max_reactants (1.0 = non-BB, 0.0 = BB or pad)
    """

    def __init__(self, records: List[Dict[str, Any]], graph_cache: GraphCache, max_reactants: int = 5):
        self.records = records
        self.graph_cache = graph_cache
        self.max_reactants = max_reactants

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[float, float, List[Dict[str, torch.Tensor]], List[float]]:
        rec = self.records[idx]
        reactants = rec["reactants"][: self.max_reactants]
        masks = rec["masks"][: self.max_reactants]

        while len(reactants) < self.max_reactants:
            reactants.append("")
            masks.append(0.0)

        r_graphs = [self.graph_cache.get(r_smi) for r_smi in reactants]
        return (
            float(rec["parent_target"]),
            float(rec["reaction_cost"]),
            r_graphs,
            [float(m) for m in masks],
        )


def collate_negative_batch(
    batch: List[Tuple[float, float, List[Dict[str, torch.Tensor]], List[float]]]
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
    """
    Collate B negative reactions with K reactants each into:
      - parent_targets: [B, 1]
      - reaction_costs: [B, 1]
      - batched_reactant_graphs: disjoint union of B * K graphs
      - reactant_masks: [B, K]
    """
    parent_targets = torch.tensor([item[0] for item in batch], dtype=torch.float32).unsqueeze(1)
    reaction_costs = torch.tensor([item[1] for item in batch], dtype=torch.float32).unsqueeze(1)
    reactant_masks = torch.tensor([item[3] for item in batch], dtype=torch.float32)  # [B, K]

    flat_graphs: List[Dict[str, torch.Tensor]] = []
    for item in batch:
        flat_graphs.extend(item[2])

    batched_reactant_graphs = batch_graphs(flat_graphs)
    return parent_targets, reaction_costs, batched_reactant_graphs, reactant_masks


def build_gine_dataloaders(
    pt_path: str,
    batch_size: int = 128,
    shuffle: bool = True,
    num_workers: int = 2,
    max_reactants: int = 5,
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    """
    Load a preprocessed .pt file (`train_gine.pt` or `val_gine.pt`) and construct
    paired DataLoaders for positive molecules and negative reactions.
    """
    payload = torch.load(pt_path, map_location="cpu")
    pos_records = payload["positive"]
    neg_records = payload["negative"]
    meta = payload.get("meta", {})

    unique_smiles = set()
    for r in pos_records:
        unique_smiles.add(r["smiles"])
    for r in neg_records:
        for smi in r["reactants"]:
            if smi:
                unique_smiles.add(smi)

    graph_cache = GraphCache(sorted(unique_smiles))

    pos_ds = PositiveMolDataset(pos_records, graph_cache)
    neg_ds = NegativeReactionDataset(neg_records, graph_cache, max_reactants=max_reactants)

    pos_loader = DataLoader(
        pos_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_positive_batch,
        pin_memory=True,
        drop_last=False,
    )
    neg_loader = DataLoader(
        neg_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_negative_batch,
        pin_memory=True,
        drop_last=False,
    )
    return pos_loader, neg_loader, meta