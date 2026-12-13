import argparse
import logging
import os
import pickle
import time

import numpy as np
import torch

from retro_star.common import (
    args,
    prepare_mlp,
    prepare_molstar_planner,
    prepare_starting_molecules,
    smiles_to_fp,
)
from retro_star.gine_value import load_gine_model
from retro_star.model import ValueMLP
from retro_star.utils import setup_logger


def retro_plan():
    parser = argparse.ArgumentParser(description="Retro* Planning Evaluation")
    parser.add_argument("--test_routes", type=str, default="dataset/routes_possible_test_hard.pkl")
    parser.add_argument("--starting_molecules", type=str, default="dataset/origin_dict.csv")
    parser.add_argument("--mlp_templates", type=str, default="one_step_model/template_rules_1.dat")
    parser.add_argument("--mlp_model_dump", type=str, default="one_step_model/saved_rollout_state_1_2048.ckpt")
    parser.add_argument("--save_folder", type=str, default="saved_models")
    parser.add_argument("--value_model", type=str, default="best_epoch_final_4.pt")
    parser.add_argument("--value_model_type", type=str, default="morgan", choices=["morgan", "gine"])
    parser.add_argument("--gine_ckpt", type=str, default=None)
    parser.add_argument("--use_value_fn", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--expansion_topk", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--fp_dim", type=int, default=2048)
    parser.add_argument("--result_folder", type=str, default="results")
    cli_args = parser.parse_args()

    setup_logger()
    device = torch.device(f"cuda:{cli_args.gpu}" if cli_args.gpu >= 0 and torch.cuda.is_available() else "cpu")

    starting_mols = prepare_starting_molecules(cli_args.starting_molecules)
    with open(cli_args.test_routes, "rb") as f:
        routes = pickle.load(f)

    one_step = prepare_mlp(cli_args.mlp_templates, cli_args.mlp_model_dump)

    if cli_args.use_value_fn:
        if cli_args.value_model_type == "gine":
            ckpt_path = cli_args.gine_ckpt or os.path.join(cli_args.save_folder, cli_args.value_model)
            logging.info(f"Loading GINE Value Network from {ckpt_path}")
            model, _ = load_gine_model(ckpt_path, device=device)
            model.eval()

            def value_fn(mol):
                return model.predict_smiles(mol, device=device)
        else:
            model = ValueMLP(
                n_layers=1,
                fp_dim=cli_args.fp_dim,
                latent_dim=128,
                dropout_rate=0.1,
                device=device,
            ).to(device)
            model_f = os.path.join(cli_args.save_folder, cli_args.value_model)
            logging.info(f"Loading Morgan ValueMLP from {model_f}")
            model.load_state_dict(torch.load(model_f, map_location=device))
            model.eval()

            def value_fn(mol):
                fp = smiles_to_fp(mol, fp_dim=cli_args.fp_dim).reshape(1, -1)
                fp = torch.FloatTensor(fp).to(device)
                return model(fp).item()
    else:
        value_fn = lambda x: 0.0

    plan_handle = prepare_molstar_planner(
        one_step=one_step,
        value_fn=value_fn,
        starting_mols=starting_mols,
        expansion_topk=cli_args.expansion_topk,
        iterations=cli_args.iterations,
        viz=False,
        viz_dir="viz",
    )

    result = {
        "succ": [],
        "cum_time": [],
        "iter": [],
        "routes": [],
        "route_cost": [],
        "route_len": [],
    }

    for i, route in enumerate(routes):
        target_mol = route[0].split(">")[0] if isinstance(route, list) else route["smiles"]
        t0 = time.time()
        succ, msg = plan_handle(target_mol)
        elapsed = time.time() - t0

        result["succ"].append(succ)
        result["cum_time"].append(elapsed)
        if succ:
            result["iter"].append(msg[1])
            result["routes"].append(msg[0].serialize())
            result["route_cost"].append(msg[0].total_cost)
            result["route_len"].append(msg[0].length)
        else:
            result["iter"].append(cli_args.iterations)
            result["routes"].append(None)
            result["route_cost"].append(np.nan)
            result["route_len"].append(np.nan)

        if (i + 1) % 10 == 0 or (i + 1) == len(routes):
            logging.info(
                f"[{i + 1}/{len(routes)}] Success Rate: {np.mean(result['succ']) * 100:.2f}% | "
                f"Avg Iter: {np.mean(result['iter']):.2f}"
            )

    os.makedirs(cli_args.result_folder, exist_ok=True)
    out_name = f"plan_{cli_args.value_model_type}.pkl"
    with open(os.path.join(cli_args.result_folder, out_name), "wb") as f:
        pickle.dump(result, f)


if __name__ == "__main__":
    retro_plan()