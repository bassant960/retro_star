"""
Preprocessing Script for GINE Value Network Training Data.

Reconstructs molecular SMILES, exact expert cost-to-go targets y_m, and
negative reaction samples (y_m, c(R^-), reactant SMILES, non-building-block masks)
from Retro*'s reaction route files + starting building blocks + 1-step model.

Why this is required:
  Original Retro* `.pt` files store 2048-bit Morgan fingerprints, which cannot
  be inverted back to molecular graphs. This script parses the source route
  trees directly so GINE receives exact RDKit graphs with identical labels.
"""

import argparse
import math
import os
import pickle
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import yaml
from rdkit import Chem, RDLogger
from tqdm import tqdm

from retro_star.common import prepare_mlp, prepare_starting_molecules
from retro_star.graph_utils import smiles_to_graph

RDLogger.DisableLog("rdApp.*")


def canonicalize_smiles(smi: str) -> str:
    """Canonicalize SMILES and strip atom-mapping numbers for consistent lookup."""
    if not smi or not isinstance(smi, str):
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi.strip()
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def parse_route_tree(
    node: Any,
    starting_mols: Set[str],
    cost_clip: float = 10.0,
) -> Tuple[str, float, List[Tuple[str, float, Set[str]]]]:
    """
    Recursively parse a Retro* synthesis route node into:
      1. Canonical SMILES of `node`
      2. Cumulative expert cost-to-go y_m from starting building blocks
      3. List of (mol_smiles, y_m, expert_reactant_set) for all non-terminal
         intermediate/target molecules in the route.

    Handles both dictionary-based trees ({'smiles': ..., 'children': ...}) and
    Retro* tuple/object route formats used across dataset versions.
    """
    # Case 1: Dict format {'smiles': str, 'children': [{'cost': float, 'children': [...]}]}
    if isinstance(node, dict):
        smi = canonicalize_smiles(node.get("smiles", node.get("mol", "")))
        children = node.get("children", [])
        if not children or smi in starting_mols:
            return smi, 0.0, []

        # Reaction node is either children[0] or directly encoded on node
        rxn_node = children[0] if isinstance(children[0], dict) and "smiles" not in children[0] else node
        rxn_cost = float(rxn_node.get("cost", rxn_node.get("rxn_cost", 0.0)))
        if rxn_cost <= 0.0 and "prob" in rxn_node:
            prob = max(float(rxn_node["prob"]), 1e-12)
            rxn_cost = min(-math.log(prob), cost_clip)
        rxn_cost = min(max(rxn_cost, 0.0), cost_clip)

        reactant_nodes = rxn_node.get("children", children)
        total_cost = rxn_cost
        collected: List[Tuple[str, float, Set[str]]] = []
        expert_reactants: Set[str] = set()

        for r_node in reactant_nodes:
            r_smi, r_cost, r_sub = parse_route_tree(r_node, starting_mols, cost_clip)
            if r_smi:
                expert_reactants.add(r_smi)
            total_cost += r_cost
            collected.extend(r_sub)

        collected.append((smi, total_cost, expert_reactants))
        return smi, total_cost, collected

    # Case 2: String leaf (building block SMILES)
    if isinstance(node, str):
        return canonicalize_smiles(node), 0.0, []

    raise ValueError(f"Unsupported route node type: {type(node)}")


def parse_reaction_string_route(
    route_str_list: List[str],
    starting_mols: Set[str],
    cost_clip: float = 10.0,
) -> List[Tuple[str, float, Set[str]]]:
    """
    Parse Retro*'s `routes_possible_*.pkl` string-encoded reaction list format:
    Each route is a list of reaction strings:
      'product_smiles>score>reactant1.reactant2'  or  'product_smiles>>reactant1.reactant2|prob'
    """
    rxn_map: Dict[str, Tuple[float, List[str]]] = {}
    all_products: Set[str] = set()
    all_reactants: Set[str] = set()

    for entry in route_str_list:
        prob = None
        if "|" in entry:
            rxn_part, prob_str = entry.rsplit("|", 1)
            try:
                prob = float(prob_str)
            except ValueError:
                prob = None
        else:
            rxn_part = entry

        parts = rxn_part.split(">")
        if len(parts) != 3:
            continue
        prod_raw, mid_score, react_raw = parts
        prod = canonicalize_smiles(prod_raw)
        reactants = [canonicalize_smiles(r) for r in react_raw.split(".") if r.strip()]

        if prob is not None:
            cost = min(-math.log(max(prob, 1e-12)), cost_clip)
        elif mid_score.strip():
            try:
                val = float(mid_score)
                cost = min(-math.log(max(val, 1e-12)) if 0.0 < val <= 1.0 else abs(val), cost_clip)
            except ValueError:
                cost = 1.0
        else:
            cost = 1.0

        rxn_map[prod] = (cost, reactants)
        all_products.add(prod)
        all_reactants.update(reactants)

    roots = list(all_products - all_reactants)
    if not roots and route_str_list:
        roots = [canonicalize_smiles(route_str_list[0].split(">")[0])]

    collected: List[Tuple[str, float, Set[str]]] = []

    def dfs(mol_smi: str, visited: Set[str]) -> float:
        if mol_smi in starting_mols or mol_smi not in rxn_map or mol_smi in visited:
            return 0.0
        visited = visited | {mol_smi}
        cost, reactants = rxn_map[mol_smi]
        total = cost
        for r in reactants:
            total += dfs(r, visited)
        collected.append((mol_smi, total, set(reactants)))
        return total

    for root in roots:
        dfs(root, set())

    return collected


def extract_samples_from_routes(
    routes: List[Any],
    starting_mols: Set[str],
    one_step_model: Any,
    expansion_topk: int = 50,
    max_reactants: int = 5,
    cost_clip: float = 10.0,
    max_routes: int = -1,
    split_name: str = "train",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generate positive (molecule -> y_m) and negative (alternative 1-step reaction)
    records from expert synthesis routes.
    """
    if max_routes > 0:
        routes = routes[:max_routes]

    positive_records: List[Dict[str, Any]] = []
    negative_records: List[Dict[str, Any]] = []
    skipped_invalid_graphs = 0

    for route in tqdm(routes, desc=f"Preprocessing {split_name} routes"):
        if isinstance(route, list) and len(route) > 0 and isinstance(route[0], str):
            mol_entries = parse_reaction_string_route(route, starting_mols, cost_clip)
        else:
            _, _, mol_entries = parse_route_tree(route, starting_mols, cost_clip)

        for mol_smi, target_val, expert_reactant_set in mol_entries:
            if not mol_smi or mol_smi in starting_mols:
                continue
            if smiles_to_graph(mol_smi) is None:
                skipped_invalid_graphs += 1
                continue

            positive_records.append(
                {
                    "smiles": mol_smi,
                    "target_value": float(target_val),
                }
            )

            # Query frozen 1-step retrosynthesis model for candidate reactions
            try:
                one_step_out = one_step_model.run(mol_smi, topk=expansion_topk)
            except Exception:
                continue

            if one_step_out is None:
                continue

            reactants_list = one_step_out.get("reactants", [])
            scores_list = one_step_out.get("scores", [])

            for rxn_str, prob in zip(reactants_list, scores_list):
                cand_reactants = [
                    canonicalize_smiles(r)
                    for r in rxn_str.split(".")
                    if r.strip()
                ]
                if len(cand_reactants) == 0 or len(cand_reactants) > max_reactants:
                    continue

                # Skip if identical to the expert ground-truth reaction
                if set(cand_reactants) == expert_reactant_set:
                    continue

                # Verify all candidate reactants convert cleanly to graphs
                if any(smiles_to_graph(r) is None for r in cand_reactants):
                    skipped_invalid_graphs += 1
                    continue

                rxn_cost = min(-math.log(max(float(prob), 1e-12)), cost_clip)
                masks = [0.0 if r in starting_mols else 1.0 for r in cand_reactants]

                padded_reactants = cand_reactants + [""] * (max_reactants - len(cand_reactants))
                padded_masks = masks + [0.0] * (max_reactants - len(masks))

                negative_records.append(
                    {
                        "parent_smiles": mol_smi,
                        "parent_target": float(target_val),
                        "reaction_cost": float(rxn_cost),
                        "reactants": padded_reactants,
                        "masks": padded_masks,
                    }
                )

    print(
        f"[{split_name}] Extracted {len(positive_records)} positive molecules, "
        f"{len(negative_records)} negative reactions "
        f"(skipped {skipped_invalid_graphs} invalid SMILES)."
    )
    return positive_records, negative_records


def load_pickle_routes(path: str) -> List[Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Route file not found: {path}\n"
            "Ensure the official Retro* dataset folder is mounted or placed in `paths.dataset_dir`."
        )
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        return list(data.values())
    if isinstance(data, list):
        return data
    raise ValueError(f"Unexpected route pickle container type {type(data)} in {path}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess Retro* routes into GINE graph datasets.")
    parser.add_argument("--config", type=str, default="configs/gine_default.yaml", help="Path to YAML config")
    parser.add_argument("--dataset_dir", type=str, default=None, help="Override dataset_dir from config")
    parser.add_argument("--one_step_dir", type=str, default=None, help="Override one_step_dir from config")
    parser.add_argument("--output_dir", type=str, default=None, help="Override processed_dir from config")
    parser.add_argument("--val_split_ratio", type=float, default=0.1, help="Used if val_routes file is absent")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dataset_dir = args.dataset_dir or cfg["paths"]["dataset_dir"]
    one_step_dir = args.one_step_dir or cfg["paths"]["one_step_dir"]
    output_dir = args.output_dir or cfg["paths"]["processed_dir"]
    os.makedirs(output_dir, exist_ok=True)

    starting_mols_path = os.path.join(dataset_dir, cfg["paths"]["starting_molecules"])
    templates_path = os.path.join(one_step_dir, cfg["paths"]["mlp_templates"])
    model_dump_path = os.path.join(one_step_dir, cfg["paths"]["mlp_model_dump"])

    print(f"Loading starting molecules from {starting_mols_path} ...")
    starting_mols = prepare_starting_molecules(starting_mols_path)
    print(f"Loaded {len(starting_mols)} starting building blocks.")

    print(f"Loading frozen 1-step model from {model_dump_path} ...")
    one_step_model = prepare_mlp(templates_path, model_dump_path)

    train_routes_path = os.path.join(dataset_dir, cfg["paths"]["train_routes"])
    val_routes_path = os.path.join(dataset_dir, cfg["paths"]["val_routes"])

    train_routes = load_pickle_routes(train_routes_path)
    if os.path.exists(val_routes_path):
        val_routes = load_pickle_routes(val_routes_path)
    else:
        split_idx = max(1, int(len(train_routes) * (1.0 - args.val_split_ratio)))
        print(f"Validation file {val_routes_path} not found; splitting {len(train_routes)} routes -> {split_idx} train / {len(train_routes) - split_idx} val.")
        val_routes = train_routes[split_idx:]
        train_routes = train_routes[:split_idx]

    prep_cfg = cfg["preprocessing"]
    train_pos, train_neg = extract_samples_from_routes(
        routes=train_routes,
        starting_mols=starting_mols,
        one_step_model=one_step_model,
        expansion_topk=prep_cfg["expansion_topk"],
        max_reactants=prep_cfg["max_reactants"],
        cost_clip=prep_cfg["reaction_cost_clip"],
        max_routes=prep_cfg["max_train_routes"],
        split_name="train",
    )
    val_pos, val_neg = extract_samples_from_routes(
        routes=val_routes,
        starting_mols=starting_mols,
        one_step_model=one_step_model,
        expansion_topk=prep_cfg["expansion_topk"],
        max_reactants=prep_cfg["max_reactants"],
        cost_clip=prep_cfg["reaction_cost_clip"],
        max_routes=prep_cfg["max_val_routes"],
        split_name="val",
    )

    train_out_path = os.path.join(output_dir, "train_gine.pt")
    val_out_path = os.path.join(output_dir, "val_gine.pt")

    torch.save(
        {
            "positive": train_pos,
            "negative": train_neg,
            "meta": {"max_reactants": prep_cfg["max_reactants"], "split": "train"},
        },
        train_out_path,
    )
    torch.save(
        {
            "positive": val_pos,
            "negative": val_neg,
            "meta": {"max_reactants": prep_cfg["max_reactants"], "split": "val"},
        },
        val_out_path,
    )
    print(f"Saved processed datasets to:\n  - {train_out_path}\n  - {val_out_path}")


if __name__ == "__main__":
    main()