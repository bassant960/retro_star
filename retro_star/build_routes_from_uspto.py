"""
Generate Multi-Step Synthesis Routes (`routes_train.pkl` and `routes_val.pkl`)
from USPTO Reaction Files (`train.txt`, `valid.txt`) via Retro*-0 Rollouts.

Input line format expected:
  reactants>>product [optional_bond_changes]
"""

import argparse
import os
import pickle
import random
from typing import List, Set

from rdkit import Chem, RDLogger
from tqdm import tqdm

from retro_star.common import (
    prepare_mlp,
    prepare_molstar_planner,
    prepare_starting_molecules,
)

RDLogger.DisableLog("rdApp.*")


def clean_canonical_smiles(smi: str) -> str:
    """Strip atom-mapping numbers and return canonical SMILES."""
    if not smi:
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def extract_unique_targets(
    txt_path: str,
    starting_mols: Set[str],
    max_targets: int = 5000,
    seed: int = 42,
) -> List[str]:
    """
    Parse `reactants>>product bond_changes` lines and extract unique non-starting
    target product SMILES.
    """
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"USPTO text file not found: {txt_path}")

    unique_products: Set[str] = set()
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ">>" not in line:
                continue
            rxn_part = line.split()[0]  # drop bond changes after space
            parts = rxn_part.split(">>")
            if len(parts) != 2:
                continue
            prod_raw = parts[1].strip()
            # Handle multi-component products if present by taking largest fragment
            if "." in prod_raw:
                prod_raw = max(prod_raw.split("."), key=len)
            canon = clean_canonical_smiles(prod_raw)
            if canon and canon not in starting_mols:
                unique_products.add(canon)

    targets = sorted(unique_products)
    rng = random.Random(seed)
    rng.shuffle(targets)
    if max_targets > 0:
        targets = targets[:max_targets]
    return targets


def serialized_route_to_list(serialized_str: str) -> List[str]:
    """
    Convert MolTree.serialize() output into the list of reaction strings
    expected by `preprocess_gine.py`.
    """
    lines = [ln.strip() for ln in serialized_str.strip().splitlines() if ln.strip()]
    return lines


def generate_routes_for_split(
    targets: List[str],
    plan_handle,
    split_name: str,
) -> List[List[str]]:
    solved_routes: List[List[str]] = []
    for smi in tqdm(targets, desc=f"Solving {split_name} targets (Retro*-0)"):
        try:
            succ, msg = plan_handle(smi)
        except Exception:
            continue
        if succ and msg is not None:
            route_tree = msg[0]
            route_lines = serialized_route_to_list(route_tree.serialize())
            if route_lines:
                solved_routes.append(route_lines)

    rate = (len(solved_routes) / max(len(targets), 1)) * 100.0
    print(f"[{split_name}] Solved {len(solved_routes)}/{len(targets)} targets ({rate:.2f}%).")
    return solved_routes


def main():
    parser = argparse.ArgumentParser(description="Build Retro* training routes from USPTO txt files.")
    parser.add_argument("--train_txt", type=str, required=True, help="Path to data/train.txt")
    parser.add_argument("--valid_txt", type=str, required=True, help="Path to data/valid.txt")
    parser.add_argument("--starting_molecules", type=str, required=True, help="Path to origin_dict.csv")
    parser.add_argument("--mlp_templates", type=str, required=True, help="Path to template_rules_1.dat")
    parser.add_argument("--mlp_model_dump", type=str, required=True, help="Path to saved_rollout_state_1_2048.ckpt")
    parser.add_argument("--output_dir", type=str, required=True, help="Where to save routes_train.pkl & routes_val.pkl")
    parser.add_argument("--max_train_targets", type=int, default=4000, help="Number of train targets to attempt")
    parser.add_argument("--max_val_targets", type=int, default=500, help="Number of valid targets to attempt")
    parser.add_argument("--iterations", type=int, default=100, help="Search iteration cap per molecule")
    parser.add_argument("--expansion_topk", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading starting building blocks from {args.starting_molecules} ...")
    starting_mols = prepare_starting_molecules(args.starting_molecules)

    print(f"Loading frozen 1-step model from {args.mlp_model_dump} ...")
    one_step = prepare_mlp(args.mlp_templates, args.mlp_model_dump)

    # Retro*-0 planner: zero heuristic value function (pure 1-step guided search)
    plan_handle = prepare_molstar_planner(
        one_step=one_step,
        value_fn=lambda x: 0.0,
        starting_mols=starting_mols,
        expansion_topk=args.expansion_topk,
        iterations=args.iterations,
        viz=False,
        viz_dir=os.path.join(args.output_dir, "viz"),
    )

    train_targets = extract_unique_targets(
        args.train_txt, starting_mols, max_targets=args.max_train_targets, seed=args.seed
    )
    val_targets = extract_unique_targets(
        args.valid_txt, starting_mols, max_targets=args.max_val_targets, seed=args.seed + 1
    )

    train_routes = generate_routes_for_split(train_targets, plan_handle, "train")
    val_routes = generate_routes_for_split(val_targets, plan_handle, "val")

    train_out = os.path.join(args.output_dir, "routes_train.pkl")
    val_out = os.path.join(args.output_dir, "routes_val.pkl")

    with open(train_out, "wb") as f:
        pickle.dump(train_routes, f)
    with open(val_out, "wb") as f:
        pickle.dump(val_routes, f)

    print(f"Saved:\n  - {train_out} ({len(train_routes)} routes)\n  - {val_out} ({len(val_routes)} routes)")


if __name__ == "__main__":
    main()