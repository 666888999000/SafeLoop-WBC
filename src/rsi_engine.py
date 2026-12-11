"""
Dual-Loop Co-Evolutionary Recursive Self-Improvement (RSI) Engine for Whole-Body Control.

Core RSI Components:
  1. Optimization Object S_k = (H_k, theta_k, M_k):
       - H_k: Parameterized QP-WBC Control Harness (12 dims: weights, PD gains, ZMP barrier)
       - theta_k: Neural Residual Acceleration Policy (PyTorch MLP)
       - M_k: Online Meta-Sensitivity Matrix (12 x 5) mapping 5-D failure diagnostics
              to parameter update directions + adaptive step scale sigma_k.
  2. Grounded Feedback & Diagnostic Attribution:
       - Autonomous multi-scenario physics verifier producing safety invariants,
         composite fitness, 5-D diagnostics d_k, and self-supervised residual targets.
  3. Iterative Strategy:
       - Inner/Outer Co-Evolution: diagnostic-directed harness proposals + advantage-weighted
         self-distillation of the residual policy from the system's own verified rollouts.
       - Safety-Gated Commit & Rollback: candidates are accepted into the Elite Archive only
         if safety invariants do not regress and fitness strictly improves.
       - Auto-Curriculum Escalation: automatically advances disturbance difficulty L -> L+1
         when mastery criteria are satisfied.
"""

from dataclasses import dataclass
import copy
import numpy as np
import torch
import torch.nn as nn

from .robot_dynamics import PlanarHumanoidDynamics
from .wbc_controller import WBCHarness, ResidualPolicyNet, HARNESS_SPEC
from .verifier import (
    AutonomousWBCVerifier,
    build_evolution_suite,
    build_ood_validation_suite,
)


@dataclass
class RSIConfig:
    mode: str = "full"  # "full", "harness_only", "param_only", "ungated_random", "reward_hacking"
    generations: int = 12
    candidates_per_gen: int = 6
    init_sigma: float = 0.14
    min_sigma: float = 0.035
    policy_epochs: int = 10
    policy_lr: float = 3e-3
    seed: int = 42
    use_curriculum: bool = True


def _build_prior_sensitivity_matrix() -> np.ndarray:
    """
    Domain-informed initial credit-assignment matrix M_0 in R^{12 x 5}:
    Columns correspond to diagnostics: [d_track, d_zmp, d_torque, d_chatter, d_posture].
    Positive entry M[i, j] > 0 means increasing normalized param i tends to REDUCE diagnostic j.
    The RSI engine updates M_k online from actual observed (delta_u, -delta_d) correlations!
    """
    # Params: 0:w_ee, 1:w_com, 2:w_torso, 3:w_posture, 4:w_tau,
    #         5:kp_ee, 6:kd_ee, 7:kp_com, 8:kd_com, 9:kp_torso, 10:alpha_zmp, 11:zmp_margin
    M = np.zeros((len(HARNESS_SPEC), 5), dtype=np.float64)
    # d_track (col 0): boost w_ee, kp_ee, kd_ee
    M[0, 0] = 0.7; M[5, 0] = 0.8; M[6, 0] = 0.3; M[4, 0] = -0.3
    # d_zmp (col 1): boost w_com, kp_com, kd_com, alpha_zmp, zmp_margin
    M[1, 1] = 0.8; M[7, 1] = 0.6; M[8, 1] = 0.5; M[10, 1] = 0.9; M[11, 1] = 0.6
    # d_torque (col 2): boost w_tau, reduce excessive kp
    M[4, 2] = 0.8; M[5, 2] = -0.3; M[7, 2] = -0.2
    # d_chatter (col 3): boost w_tau, kd_ee, kd_com, reduce excessive kp_ee
    M[4, 3] = 0.7; M[6, 3] = 0.4; M[8, 3] = 0.4; M[5, 3] = -0.5; M[7, 3] = -0.3
    # d_posture (col 4): boost w_torso, kp_torso, w_posture
    M[2, 4] = 0.8; M[9, 4] = 0.7; M[3, 4] = 0.4
    return M


class RSIEngine:
    def __init__(self, cfg: RSIConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)

        self.dyn = PlanarHumanoidDynamics()
        penalize_smooth = (cfg.mode != "reward_hacking")
        self.verifier = AutonomousWBCVerifier(self.dyn, penalize_smoothness=penalize_smooth)
        self.ood_suite = build_ood_validation_suite()

        # Always evaluate against a fixed canonical benchmark (Difficulty 2) for fair cross-generation tracking
        self.canonical_suite = build_evolution_suite(difficulty_level=2)

        self.use_harness_opt = cfg.mode in ("full", "harness_only", "ungated_random", "reward_hacking")
        self.use_policy_opt = cfg.mode in ("full", "param_only", "reward_hacking")
        self.use_diagnostics = cfg.mode in ("full", "harness_only", "reward_hacking")
        self.use_safety_gate = cfg.mode in ("full", "harness_only", "param_only", "reward_hacking")

        # Initial system state S_0 = (H_0, theta_0, M_0)
        self.harness = WBCHarness()
        self.policy = ResidualPolicyNet(obs_dim=16, act_dim=5, hidden_dim=64, max_res=12.0)
        self.M_sens = _build_prior_sensitivity_matrix()
        self.sigma = cfg.init_sigma
        self.curriculum_level = 1 if cfg.use_curriculum else 2

        # Elite archive & replay buffer for self-distillation
        self.archive = []
        self.replay_buffer = []  # list of (obs, target_res, adv)
        self.max_buffer = 6000

    def _distill_residual_policy(self, policy: ResidualPolicyNet, telemetry: list) -> ResidualPolicyNet:
        """
        Self-supervised Advantage-Weighted Regression (AWR) on verified proprioceptive telemetry.
        Returns a cloned, updated policy candidate without mutating the incumbent before gating.
        """
        cand_policy = copy.deepcopy(policy)
        if not telemetry:
            return cand_policy

        # Add new telemetry to rolling replay buffer
        buf = self.replay_buffer + telemetry
        if len(buf) > self.max_buffer:
            buf = buf[-self.max_buffer:]

        obs_arr = np.array([x[0] for x in buf], dtype=np.float32)
        tgt_arr = np.array([x[1] for x in buf], dtype=np.float32)
        adv_arr = np.array([x[2] for x in buf], dtype=np.float32)
        # Normalize advantage weights
        w_arr = adv_arr / (np.mean(adv_arr) + 1e-6)
        w_arr = np.clip(w_arr, 0.1, 4.0)

        obs_t = torch.from_numpy(obs_arr)
        tgt_t = torch.from_numpy(tgt_arr)
        w_t = torch.from_numpy(w_arr).unsqueeze(1)

        optimizer = torch.optim.Adam(cand_policy.parameters(), lr=self.cfg.policy_lr, weight_decay=1e-4)
        cand_policy.train()
        n = obs_t.shape[0]
        batch_size = min(256, n)

        for _ in range(self.cfg.policy_epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                pred = cand_policy(obs_t[idx])
                loss = torch.mean(w_t[idx] * (pred - tgt_t[idx]) ** 2)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cand_policy.parameters(), 2.0)
                optimizer.step()

        cand_policy.eval()
        return cand_policy

    def _propose_harness_candidates(self, u_curr: np.ndarray, diag_curr: np.ndarray) -> list:
        """
        Generate candidate harness vectors using diagnostic-directed gradient approximation
        plus isotropic exploration.
        """
        candidates = []
        n_cand = self.cfg.candidates_per_gen

        if self.use_diagnostics:
            # Diagnostic-directed drift: focus on top failure modes
            diag_weights = np.maximum(diag_curr, 0.0)
            if np.sum(diag_weights) > 1e-6:
                diag_weights = diag_weights / np.sum(diag_weights)
            drift = self.M_sens @ diag_weights
            drift_norm = np.linalg.norm(drift)
            if drift_norm > 1e-6:
                drift = drift / drift_norm

            # 1) Pure diagnostic step
            candidates.append(np.clip(u_curr + 0.9 * self.sigma * drift, 0.0, 1.0))
            # 2) Diagnostic + moderate noise
            for k in range(1, n_cand - 1):
                noise = self.rng.normal(0.0, self.sigma, size=u_curr.shape)
                alpha_d = 0.65 if k <= (n_cand // 2) else 0.25
                u_cand = np.clip(u_curr + alpha_d * self.sigma * drift + (1.0 - 0.3 * alpha_d) * noise, 0.0, 1.0)
                candidates.append(u_cand)
            # 3) Pure exploratory step
            candidates.append(np.clip(u_curr + self.rng.normal(0.0, 1.2 * self.sigma, size=u_curr.shape), 0.0, 1.0))
        else:
            # Ungated / random baseline: pure Gaussian perturbation
            for _ in range(n_cand):
                u_cand = np.clip(u_curr + self.rng.normal(0.0, self.sigma * 1.15, size=u_curr.shape), 0.0, 1.0)
                candidates.append(u_cand)

        return candidates

    def _update_meta_sensitivity(self, u_base: np.ndarray, d_base: np.ndarray, eval_pairs: list):
        """
        Meta-RSI update: adapt sensitivity matrix M_k using observed (delta_u, delta_diag)
        from the current generation's candidate evaluations.
        """
        lr_meta = 0.22
        for u_cand, d_cand in eval_pairs:
            du = u_cand - u_base
            dd = d_base - d_cand  # positive if diagnostic improved (decreased)
            du_norm2 = float(np.dot(du, du))
            if du_norm2 < 1e-6:
                continue
            # Rank-1 Hebbian / least-squares sensitivity update
            grad_est = np.outer(du, dd) / (du_norm2 + 0.05)
            self.M_sens = (1.0 - lr_meta) * self.M_sens + lr_meta * np.clip(grad_est, -2.0, 2.0)

    def _passes_safety_gate(self, cand_eval: dict, base_eval: dict) -> bool:
        """Strict anti-regression & safety invariant gate."""
        if not self.use_safety_gate:
            return True
        # No increase in fall rate
        if cand_eval["fall_rate"] > base_eval["fall_rate"] + 1e-6:
            return False
        # No significant regression in ZMP violation rate
        if cand_eval["zmp_viol_rate"] > max(base_eval["zmp_viol_rate"] * 1.15 + 0.005, 0.015):
            return False
        # Must strictly improve composite fitness
        return cand_eval["fitness"] > base_eval["fitness"] + 0.05

    def run(self) -> dict:
        history = []

        # Evaluate initial S_0 on canonical suite + OOD suite
        curr_canon = self.verifier.evaluate_suite(
            self.harness, self.canonical_suite, self.policy,
            use_residual=self.use_policy_opt, collect_telemetry=self.use_policy_opt
        )
        curr_ood = self.verifier.evaluate_suite(
            self.harness, self.ood_suite, self.policy,
            use_residual=self.use_policy_opt, collect_telemetry=False
        )
        if self.use_policy_opt and curr_canon["telemetry"]:
            self.replay_buffer.extend(curr_canon["telemetry"])

        self.archive.append({
            "gen": 0,
            "harness": self.harness.to_dict(),
            "canon_fitness": curr_canon["fitness"],
            "ood_fitness": curr_ood["fitness"],
        })

        history.append(self._pack_log(0, curr_canon, curr_ood, committed=True, commit_type="init"))

        for gen in range(1, self.cfg.generations + 1):
            active_suite = build_evolution_suite(self.curriculum_level)
            base_active = self.verifier.evaluate_suite(
                self.harness, active_suite, self.policy,
                use_residual=self.use_policy_opt, collect_telemetry=False
            )

            committed = False
            commit_type = "rollback"

            # ---------------- Phase A: Diagnostic Harness Evolution ----------------
            if self.use_harness_opt:
                u_curr = self.harness.to_normalized_vector()
                cand_vecs = self._propose_harness_candidates(u_curr, base_active["diagnostics"])

                best_cand_h = None
                best_cand_eval = None
                eval_pairs = []

                for u_cand in cand_vecs:
                    h_cand = WBCHarness.from_normalized_vector(u_cand)
                    ev = self.verifier.evaluate_suite(
                        h_cand, active_suite, self.policy,
                        use_residual=self.use_policy_opt, collect_telemetry=False
                    )
                    eval_pairs.append((u_cand, ev["diagnostics"]))
                    if best_cand_eval is None or ev["fitness"] > best_cand_eval["fitness"]:
                        best_cand_h = h_cand
                        best_cand_eval = ev

                # Meta-update sensitivity matrix M_k from observed dynamics responses
                if self.use_diagnostics:
                    self._update_meta_sensitivity(u_curr, base_active["diagnostics"], eval_pairs)

                # Safety-gated commit for Harness
                if self._passes_safety_gate(best_cand_eval, base_active):
                    self.harness = best_cand_h
                    base_active = best_cand_eval
                    committed = True
                    commit_type = "harness"
                    # Slightly expand sigma on success (1/5th-like adaptation)
                    self.sigma = min(0.20, self.sigma * 1.06)
                else:
                    # Shrink search radius on rollback
                    self.sigma = max(self.cfg.min_sigma, self.sigma * 0.88)

            # ---------------- Phase B: Self-Distilled Residual Policy Update ----------------
            if self.use_policy_opt:
                # Collect fresh telemetry using current elite harness
                tel_eval = self.verifier.evaluate_suite(
                    self.harness, active_suite, self.policy,
                    use_residual=True, collect_telemetry=True
                )
                cand_policy = self._distill_residual_policy(self.policy, tel_eval["telemetry"])
                pol_eval = self.verifier.evaluate_suite(
                    self.harness, active_suite, cand_policy,
                    use_residual=True, collect_telemetry=False
                )
                if self._passes_safety_gate(pol_eval, base_active):
                    self.policy = cand_policy
                    base_active = pol_eval
                    self.replay_buffer = (self.replay_buffer + tel_eval["telemetry"])[-self.max_buffer:]
                    committed = True
                    commit_type = "both" if commit_type == "harness" else "policy"

            # ---------------- Phase C: Auto-Curriculum Escalation ----------------
            if self.cfg.use_curriculum and self.curriculum_level < 3:
                thresh = 50.0 if self.curriculum_level == 1 else 42.0
                if base_active["fall_rate"] == 0.0 and base_active["fitness"] >= thresh:
                    self.curriculum_level += 1

            # Evaluate current committed state on fixed Canonical & OOD benchmarks
            curr_canon = self.verifier.evaluate_suite(
                self.harness, self.canonical_suite, self.policy,
                use_residual=self.use_policy_opt, collect_telemetry=False
            )
            curr_ood = self.verifier.evaluate_suite(
                self.harness, self.ood_suite, self.policy,
                use_residual=self.use_policy_opt, collect_telemetry=False
            )

            if committed:
                self.archive.append({
                    "gen": gen,
                    "harness": self.harness.to_dict(),
                    "canon_fitness": curr_canon["fitness"],
                    "ood_fitness": curr_ood["fitness"],
                })

            history.append(self._pack_log(gen, curr_canon, curr_ood, committed=committed, commit_type=commit_type))

        return {
            "mode": self.cfg.mode,
            "seed": self.cfg.seed,
            "final_harness": self.harness.to_dict(),
            "final_curriculum_level": self.curriculum_level,
            "archive_size": len(self.archive),
            "history": history,
            "best_policy_state": copy.deepcopy(self.policy.state_dict()),
        }

    def _pack_log(self, gen: int, canon: dict, ood: dict, committed: bool, commit_type: str) -> dict:
        return {
            "gen": gen,
            "curriculum_level": self.curriculum_level,
            "sigma": float(self.sigma),
            "committed": committed,
            "commit_type": commit_type,
            "canon_fitness": canon["fitness"],
            "canon_ee_rmse": canon["ee_rmse"],
            "canon_zmp_viol": canon["zmp_viol_rate"],
            "canon_tau_sat": canon["tau_sat_rate"],
            "canon_chatter": canon["mean_chatter"],
            "canon_torso_rmse": canon["torso_rmse"],
            "canon_fall_rate": canon["fall_rate"],
            "canon_diagnostics": canon["diagnostics"].tolist(),
            "ood_fitness": ood["fitness"],
            "ood_ee_rmse": ood["ee_rmse"],
            "ood_zmp_viol": ood["zmp_viol_rate"],
            "ood_chatter": ood["mean_chatter"],
            "ood_fall_rate": ood["fall_rate"],
        }
