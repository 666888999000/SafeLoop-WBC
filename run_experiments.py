"""
Main experiment runner for the Minimal RSI-WBC Closed-Loop System.

Runs:
  1. Static Baseline QP-WBC (Gen 0)
  2. Full RSI-WBC (Diagnostic Harness + Self-Distilled Residual + Safety Gate + Auto-Curriculum)
  3. Ablation: Harness-Only RSI (no neural residual policy)
  4. Ablation: Param-Only RSI (fixed harness, neural residual self-distillation only)
  5. Ablation: Ungated Random RSI (no diagnostic credit assignment, no safety gate)
  6. Failure-Mode Demo: Reward-Hacking RSI (smoothness penalty removed from verifier)

Across multiple random seeds for statistical rigor, saves JSON logs, trained PyTorch
weights, and detailed time-series traces for plotting.
"""

import json
import os
import time
import numpy as np
import torch

from src.robot_dynamics import PlanarHumanoidDynamics
from src.wbc_controller import WBCHarness, ResidualPolicyNet
from src.verifier import AutonomousWBCVerifier, build_evolution_suite, build_ood_validation_suite
from src.rsi_engine import RSIEngine, RSIConfig


def run_all_experiments(seeds=(42, 101, 2026), generations=16):
    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)

    modes = [
        ("full", "Full RSI-WBC (Ours)"),
        ("harness_only", "Harness-Only RSI"),
        ("param_only", "Param-Only RSI"),
        ("ungated_random", "Ungated Random RSI"),
        ("reward_hacking", "Reward-Hacking (No Smoothness)"),
    ]

    all_results = {
        "meta": {
            "seeds": list(seeds),
            "generations": generations,
            "modes": dict(modes),
        },
        "runs": {},
    }

    best_full_state = None
    best_full_harness = None
    best_full_ood = -1e9

    t0_all = time.time()
    for mode, label in modes:
        print(f"\n=== Running [{label}] across seeds {seeds} ===")
        mode_runs = []
        for seed in seeds:
            t0 = time.time()
            cfg = RSIConfig(
                mode=mode,
                generations=generations,
                candidates_per_gen=6,
                seed=seed,
                use_curriculum=(mode in ("full", "harness_only", "reward_hacking")),
            )
            engine = RSIEngine(cfg)
            res = engine.run()
            elapsed = time.time() - t0

            h0 = res["history"][0]
            hf = res["history"][-1]
            print(
                f"  seed={seed:4d} | time={elapsed:5.1f}s | "
                f"Canon: {h0['canon_fitness']:5.1f} -> {hf['canon_fitness']:5.1f} "
                f"(EE: {h0['canon_ee_rmse']*100:.2f} -> {hf['canon_ee_rmse']*100:.2f} cm, "
                f"ZMPv: {h0['canon_zmp_viol']*100:.1f}% -> {hf['canon_zmp_viol']*100:.1f}%, "
                f"Chat: {h0['canon_chatter']:.0f} -> {hf['canon_chatter']:.0f}) | "
                f"OOD: {h0['ood_fitness']:5.1f} -> {hf['ood_fitness']:5.1f} | "
                f"Curric: L{res['final_curriculum_level']} | Arch: {res['archive_size']}",
                flush=True,
            )

            if mode == "full" and hf["ood_fitness"] > best_full_ood:
                best_full_ood = hf["ood_fitness"]
                best_full_state = res["best_policy_state"]
                best_full_harness = WBCHarness(**res["final_harness"])

            # Strip tensor state_dict before JSON serialization
            res_json = {k: v for k, v in res.items() if k != "best_policy_state"}
            mode_runs.append(res_json)

        all_results["runs"][mode] = mode_runs

    # Save best Full RSI-WBC checkpoint
    if best_full_state is not None:
        torch.save(
            {
                "policy_state_dict": best_full_state,
                "harness": best_full_harness.to_dict(),
            },
            os.path.join(out_dir, "best_rsi_wbc.pt"),
        )

    # Record detailed time-series traces (Before RSI vs After Full RSI-WBC) on combined_stress & ood_heavy_push
    dyn = PlanarHumanoidDynamics()
    verifier = AutonomousWBCVerifier(dyn, penalize_smoothness=True)
    init_harness = WBCHarness()
    best_policy = ResidualPolicyNet()
    best_policy.load_state_dict(best_full_state)
    best_policy.eval()

    stress_cfg = build_evolution_suite(difficulty_level=2)[3]  # combined_stress
    ood_cfg = build_ood_validation_suite()[0]  # ood_heavy_push

    trace_before_stress = verifier.rollout_scenario(
        init_harness, stress_cfg, residual_policy=None, use_residual=False, record_trace=True
    )
    trace_after_stress = verifier.rollout_scenario(
        best_full_harness, stress_cfg, residual_policy=best_policy, use_residual=True, record_trace=True
    )
    trace_before_ood = verifier.rollout_scenario(
        init_harness, ood_cfg, residual_policy=None, use_residual=False, record_trace=True
    )
    trace_after_ood = verifier.rollout_scenario(
        best_full_harness, ood_cfg, residual_policy=best_policy, use_residual=True, record_trace=True
    )

    all_results["traces"] = {
        "before_stress": {k: v for k, v in trace_before_stress.items() if k not in ("telemetry", "diagnostics")},
        "after_stress": {k: v for k, v in trace_after_stress.items() if k not in ("telemetry", "diagnostics")},
        "before_ood": {k: v for k, v in trace_before_ood.items() if k not in ("telemetry", "diagnostics")},
        "after_ood": {k: v for k, v in trace_after_ood.items() if k not in ("telemetry", "diagnostics")},
    }

    # Evaluate Reward-Hacking final controller with the TRUE (smoothness-penalized) verifier to expose Goodhart's Law!
    rh_run = all_results["runs"]["reward_hacking"][0]
    rh_harness = WBCHarness(**rh_run["final_harness"])
    rh_true_canon = verifier.evaluate_suite(rh_harness, build_evolution_suite(2), use_residual=False)
    rh_true_ood = verifier.evaluate_suite(rh_harness, build_ood_validation_suite(), use_residual=False)
    all_results["reward_hacking_audit"] = {
        "proxy_canon_fitness": rh_run["history"][-1]["canon_fitness"],
        "true_canon_fitness": rh_true_canon["fitness"],
        "true_ood_fitness": rh_true_ood["fitness"],
        "canon_chatter": rh_true_canon["mean_chatter"],
        "canon_ee_rmse": rh_true_canon["ee_rmse"],
    }

    out_path = os.path.join(out_dir, "experiment_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nAll experiments finished in {time.time() - t0_all:.1f}s. Saved to {out_path}")
    print("Reward-Hacking Audit:", all_results["reward_hacking_audit"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Minimal RSI-WBC Closed-Loop Experiments")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 2026])
    parser.add_argument("--generations", type=int, default=16)
    args = parser.parse_args()
    run_all_experiments(seeds=tuple(args.seeds), generations=args.generations)
