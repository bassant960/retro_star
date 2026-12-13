"""
Unified Benchmark Evaluation Script for Retro* (Morgan Baseline vs. GINE).

Runs Experiment A (`--model_type morgan`) or Experiment B (`--model_type gine`)
on the exact same 190 test targets, starting materials, 1-step retrosynthesis
model, and Retro* search parameters.

Outputs saved to `<output_dir>/`:
  - per_target_results.csv  (every target's success, iterations, time, cost, length, route, error)
  - summary_metrics.json    (aggregate metrics across all targets and solved-only subsets)
  - raw_results.pkl         (full serialized routes for downstream inspection)
"""

import argparse
import csv
import json
import os
import pickle
import time
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from tqdm import tqdm

from retro_star.common import (
    prepare_mlp,
    prepare_molstar_planner,
    prepare_starting_molecules,
    smiles_to_fp,
)
from retro_star.gine_value import load_gine_model
from retro_star.model import ValueMLP
from retro_star.utils import setup_logger


def extract_target_smiles(test_routes: Any) -> List[str]:
    """Extract the ordered list of 190 target SMILES from `routes_possible_test_hard.pkl`."""
    if isinstance(test_routes, dict):
        items = list(test_routes.values())
    elif isinstance(test_routes, list):
        items = test_routes
    else:
        raise ValueError(f"Unsupported test_routes container type: {type(test_routes)}")

    targets: List[str] = []
    for item in items:
        if isinstance(item, str):
            targets.append(item.strip())
        elif isinstance(item, list) and len(item) > 0 and isinstance(item[0], str):
            targets.append(item[0].split(">")[0].strip())
        elif isinstance(item, dict):
            targets.append((item.get("smiles") or item.get("mol")).strip())
        else:
            raise ValueError(f"Cannot extract target SMILES from route entry: {type(item)}")
    return targets


def main():
    parser = argparse.ArgumentParser(description="Evaluate Morgan or GINE Value Network on 190 Retro* Test Targets")
    parser.add_argument("--config", type=str, default="configs/gine_default.yaml")
    parser.add_argument("--model_type", type=str, required=True, choices=["morgan", "gine"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to Morgan or GINE .pt checkpoint")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to store evaluation CSV & JSON")
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--one_step_dir", type=str, default=None)
    parser.add_argument("--max_targets", type=int, default=-1, help="Optional subset limit for smoke testing (-1 = all 190)")
    args = parser.parse_args()

    setup_logger()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    eval_cfg = cfg["evaluation"]
    gpu_id = int(eval_cfg["gpu"])
    device = torch.device(f"cuda:{gpu_id}" if gpu_id >= 0 and torch.cuda.is_available() else "cpu")
    print(f"[Evaluate {args.model_type.upper()}] Device: {device}")

    dataset_dir = args.dataset_dir or cfg["paths"]["dataset_dir"]
    one_step_dir = args.one_step_dir or cfg["paths"]["one_step_dir"]

    starting_mols_path = os.path.join(dataset_dir, cfg["paths"]["starting_molecules"])
    test_routes_path = os.path.join(dataset_dir, cfg["paths"]["test_routes"])
    templates_path = os.path.join(one_step_dir, cfg["paths"]["mlp_templates"])
    model_dump_path = os.path.join(one_step_dir, cfg["paths"]["mlp_model_dump"])

    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(cfg["experiment"]["output_root"], f"eval_{args.model_type}")
    os.makedirs(output_dir, exist_ok=True)

    starting_mols = prepare_starting_molecules(starting_mols_path)
    with open(test_routes_path, "rb") as f:
        raw_test_routes = pickle.load(f)
    target_smiles_list = extract_target_smiles(raw_test_routes)
    if args.max_targets > 0:
        target_smiles_list = target_smiles_list[: args.max_targets]

    print(f"[Evaluate {args.model_type.upper()}] Loaded {len(target_smiles_list)} test targets.")
    one_step = prepare_mlp(templates_path, model_dump_path)

    fp_dim = int(eval_cfg["fp_dim"])
    if args.model_type == "morgan":
        ckpt_path = args.checkpoint or os.path.join(
            cfg["paths"]["saved_models_dir"], cfg["paths"]["morgan_checkpoint"]
        )
        print(f"[Evaluate MORGAN] Loading checkpoint: {ckpt_path}")
        model = ValueMLP(
            n_layers=1,
            fp_dim=fp_dim,
            latent_dim=128,
            dropout_rate=0.1,
            device=device,
        ).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()

        def value_fn(mol: str) -> float:
            fp = smiles_to_fp(mol, fp_dim=fp_dim).reshape(1, -1)
            fp_t = torch.FloatTensor(fp).to(device)
            return float(model(fp_t).item())

    else:
        if not args.checkpoint:
            raise ValueError("--checkpoint is required when --model_type gine is selected.")
        ckpt_path = args.checkpoint
        print(f"[Evaluate GINE] Loading checkpoint: {ckpt_path}")
        model, _ = load_gine_model(ckpt_path, device=device)
        model.eval()

        def value_fn(mol: str) -> float:
            return model.predict_smiles(mol, device=device)

    iterations = int(eval_cfg["iterations"])
    expansion_topk = int(eval_cfg["expansion_topk"])

    plan_handle = prepare_molstar_planner(
        one_step=one_step,
        value_fn=value_fn,
        starting_mols=starting_mols,
        expansion_topk=expansion_topk,
        iterations=iterations,
        viz=False,
        viz_dir=os.path.join(output_dir, "viz"),
    )

    rows: List[Dict[str, Any]] = []
    raw_records: List[Dict[str, Any]] = []

    for idx, target_mol in enumerate(tqdm(target_smiles_list, desc=f"Planning ({args.model_type})")):
        t0 = time.time()
        error_msg = ""
        try:
            succ, msg = plan_handle(target_mol)
        except Exception as exc:
            succ = False
            msg = None
            error_msg = repr(exc)
        elapsed = time.time() - t0

        if succ and msg is not None:
            num_iter = int(msg[1])
            route_str = msg[0].serialize()
            route_cost = float(msg[0].total_cost)
            route_len = int(msg[0].length)
        else:
            num_iter = iterations
            route_str = ""
            route_cost = float("nan")
            route_len = -1

        row = {
            "target_idx": idx,
            "target_smiles": target_mol,
            "success": int(bool(succ)),
            "iterations": num_iter,
            "planning_time_sec": round(elapsed, 4),
            "route_cost": round(route_cost, 6) if not np.isnan(route_cost) else "",
            "route_length": route_len if route_len >= 0 else "",
            "error": error_msg,
        }
        rows.append(row)
        raw_records.append({**row, "serialized_route": route_str})

    # Write per-target CSV
    csv_path = os.path.join(output_dir, "per_target_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "target_idx",
                "target_smiles",
                "success",
                "iterations",
                "planning_time_sec",
                "route_cost",
                "route_length",
                "error",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(output_dir, "raw_results.pkl"), "wb") as f:
        pickle.dump(raw_records, f)

    # Aggregate metrics
    succ_arr = np.array([r["success"] for r in rows], dtype=np.float64)
    iter_all = np.array([r["iterations"] for r in rows], dtype=np.float64)
    time_all = np.array([r["planning_time_sec"] for r in rows], dtype=np.float64)

    solved_rows = [r for r in rows if r["success"] == 1]
    solved_iters = [r["iterations"] for r in solved_rows]
    solved_times = [r["planning_time_sec"] for r in solved_rows]
    solved_costs = [float(r["route_cost"]) for r in solved_rows if r["route_cost"] != ""]
    solved_lens = [int(r["route_length"]) for r in solved_rows if r["route_length"] != ""]

    summary = {
        "model_type": args.model_type,
        "checkpoint": ckpt_path,
        "num_targets": len(rows),
        "num_solved": int(succ_arr.sum()),
        "num_failed": int(len(rows) - succ_arr.sum()),
        "success_rate_pct": round(float(succ_arr.mean() * 100.0), 4),
        "failure_rate_pct": round(float((1.0 - succ_arr.mean()) * 100.0), 4),
        "avg_iterations_all": round(float(iter_all.mean()), 4),
        "avg_iterations_solved": round(float(np.mean(solved_iters)), 4) if solved_iters else None,
        "avg_planning_time_sec_all": round(float(time_all.mean()), 4),
        "avg_planning_time_sec_solved": round(float(np.mean(solved_times)), 4) if solved_times else None,
        "avg_route_cost_solved": round(float(np.mean(solved_costs)), 4) if solved_costs else None,
        "avg_route_length_solved": round(float(np.mean(solved_lens)), 4) if solved_lens else None,
        "search_iterations_cap": iterations,
        "expansion_topk": expansion_topk,
    }

    summary_path = os.path.join(output_dir, "summary_metrics.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"SUMMARY METRICS ({args.model_type.upper()})")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k:<30}: {v}")
    print(f"\nSaved per-target CSV to: {csv_path}")
    print(f"Saved summary JSON to:   {summary_path}")


if __name__ == "__main__":
    main()