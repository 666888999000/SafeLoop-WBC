"""
Autonomous Grounded Physics Verifier & Structured Diagnostic Engine for RSI-WBC.

Evaluates a candidate (WBCHarness, ResidualPolicyNet) pair across deterministic
multi-scenario stress suites, computes safety invariants, composite fitness,
5-D structured failure diagnostics, and extracts self-supervised residual dynamics
distillation samples from proprioceptive telemetry (zero human supervision).
"""

from dataclasses import dataclass
import numpy as np

from .robot_dynamics import PlanarHumanoidDynamics
from .wbc_controller import WBCHarness, ResidualPolicyNet, QPWholeBodyController


@dataclass
class ScenarioConfig:
    name: str
    duration: float = 2.0
    dt: float = 0.01
    ee_amp_x: float = 0.12
    ee_amp_z: float = 0.09
    ee_omega: float = 2.5
    ee_phase: float = 0.0
    payload_mass: float = 0.0
    damping_scale: float = 1.0
    # List of (t_start, t_end, fx, fz) external torso pushes
    pushes: tuple = ()


def build_evolution_suite(difficulty_level: int = 1) -> list:
    """
    Build the curriculum-indexed autonomous verification suite.
    difficulty_level in {1, 2, 3} scales push impulses, payload mismatch, and speed.
    """
    s = {1: 0.75, 2: 1.0, 3: 1.25}.get(difficulty_level, 1.0)
    return [
        ScenarioConfig(
            name="nominal_track",
            duration=2.0,
            ee_amp_x=0.12,
            ee_amp_z=0.09,
            ee_omega=2.4 * (0.92 + 0.08 * s),
            payload_mass=0.0,
            damping_scale=1.25,
            pushes=(),
        ),
        ScenarioConfig(
            name="push_recovery",
            duration=2.0,
            ee_amp_x=0.11,
            ee_amp_z=0.08,
            ee_omega=2.3,
            payload_mass=0.5 * s,
            damping_scale=1.15,
            pushes=(
                (0.45, 0.65, 42.0 * s, 0.0),
                (1.25, 1.45, -38.0 * s, 0.0),
            ),
        ),
        ScenarioConfig(
            name="payload_mismatch",
            duration=2.0,
            ee_amp_x=0.12,
            ee_amp_z=0.09,
            ee_omega=2.4,
            payload_mass=2.2 * s,
            damping_scale=1.35,
            pushes=(),
        ),
        ScenarioConfig(
            name="combined_stress",
            duration=2.0,
            ee_amp_x=0.11,
            ee_amp_z=0.08,
            ee_omega=2.5,
            payload_mass=1.8 * s,
            damping_scale=1.50,
            pushes=(
                (0.55, 0.75, 36.0 * s, 0.0),
                (1.35, 1.53, -34.0 * s, 0.0),
            ),
        ),
    ]


def build_ood_validation_suite() -> list:
    """Held-out Out-of-Distribution (OOD) validation suite for anti-overfitting & gating."""
    return [
        ScenarioConfig(
            name="ood_heavy_push",
            duration=2.0,
            ee_amp_x=0.11,
            ee_amp_z=0.09,
            ee_omega=2.6,
            ee_phase=1.1,
            payload_mass=2.8,
            damping_scale=1.60,
            pushes=(
                (0.40, 0.60, -46.0, 0.0),
                (1.15, 1.35, 48.0, 0.0),
            ),
        ),
        ScenarioConfig(
            name="ood_fast_agile",
            duration=2.0,
            ee_amp_x=0.13,
            ee_amp_z=0.10,
            ee_omega=3.1,
            ee_phase=0.6,
            payload_mass=2.0,
            damping_scale=1.40,
            pushes=(
                (0.80, 0.98, 40.0, -10.0),
            ),
        ),
    ]


def ee_reference_trajectory(t: float, p_ee_center: np.ndarray, cfg: ScenarioConfig):
    """Smooth Lissajous figure-8 reference position, velocity, and acceleration."""
    w = cfg.ee_omega
    ph = cfg.ee_phase
    ax, az = cfg.ee_amp_x, cfg.ee_amp_z
    # Smooth ramp-in over first 0.25s to avoid initial impulse
    ramp = min(1.0, t / 0.25)

    px = p_ee_center[0] + ramp * ax * np.sin(w * t + ph)
    pz = p_ee_center[1] + ramp * az * np.sin(2.0 * w * t + ph)
    vx = ramp * ax * w * np.cos(w * t + ph)
    vz = ramp * az * (2.0 * w) * np.cos(2.0 * w * t + ph)
    acc_x = -ramp * ax * (w ** 2) * np.sin(w * t + ph)
    acc_z = -ramp * az * ((2.0 * w) ** 2) * np.sin(2.0 * w * t + ph)

    return (
        np.array([px, pz], dtype=np.float64),
        np.array([vx, vz], dtype=np.float64),
        np.array([acc_x, acc_z], dtype=np.float64),
    )


class AutonomousWBCVerifier:
    """Grounded physics verifier computing safety invariants, fitness, and 5-D diagnostics."""

    def __init__(self, dynamics: PlanarHumanoidDynamics = None, penalize_smoothness: bool = True):
        self.dyn = dynamics if dynamics is not None else PlanarHumanoidDynamics()
        self.penalize_smoothness = penalize_smoothness

    def rollout_scenario(
        self,
        harness: WBCHarness,
        cfg: ScenarioConfig,
        residual_policy: ResidualPolicyNet = None,
        use_residual: bool = True,
        collect_telemetry: bool = False,
        record_trace: bool = False,
    ) -> dict:
        ctrl = QPWholeBodyController(
            self.dyn, harness, residual_policy=residual_policy, use_residual=use_residual
        )
        q, dq = self.dyn.default_standing_pose()
        kin0 = self.dyn.forward_kinematics(q, dq, payload_mass=0.0)
        p_ee_center = kin0["p_ee"].copy()

        steps = int(round(cfg.duration / cfg.dt))
        prev_zmp = float(kin0["p_com"][0])
        prev_tau = np.zeros(5, dtype=np.float64)

        ee_errs = []
        com_errs = []
        torso_errs = []
        zmp_viols = 0
        fric_viols = 0
        tau_sats = 0
        chatter_vals = []
        tau_norms = []
        fell = False
        liftoff_streak = 0

        telemetry = []
        trace = {
            "t": [], "p_ee": [], "p_ee_ref": [], "p_com": [],
            "p_zmp": [], "theta_torso": [], "tau": [], "barrier": [],
        } if record_trace else None

        for step in range(steps):
            t = step * cfg.dt
            p_ref, v_ref, a_ref = ee_reference_trajectory(t, p_ee_center, cfg)

            # External torso push force
            f_ext = np.zeros(2, dtype=np.float64)
            for (t0, t1, fx, fz) in cfg.pushes:
                if t0 <= t <= t1:
                    f_ext[0] += fx
                    f_ext[1] += fz

            tau_cmd, ctrl_info = ctrl.compute_control(
                q, dq, p_ref, v_ref, a_ref, prev_zmp=prev_zmp
            )
            q_next, dq_next, phys = self.dyn.step_rk4(
                q, dq, tau_cmd, cfg.dt,
                payload_mass=cfg.payload_mass,
                f_ext_torso=f_ext,
                damping_scale=cfg.damping_scale,
            )

            # Measure actual acceleration from proprioceptive telemetry
            ddq_actual = (dq_next - dq) / cfg.dt
            tau_app = phys["tau_applied"]

            ee_err = float(np.linalg.norm(p_ref - phys["p_ee"]))
            com_err = float(abs(ctrl.p_com_ref[0] - phys["p_com"][0]))
            torso_err = float(abs(phys["theta_torso"]))
            p_zmp = phys["p_zmp"]
            fz = phys["f_grf_z"]
            fx = phys["f_grf_x"]

            # Safety invariant checks
            zmp_out = (p_zmp < self.dyn.p.foot_heel) or (p_zmp > self.dyn.p.foot_toe) or (fz < 20.0)
            fric_out = (fz < 20.0) or (abs(fx) > self.dyn.p.mu_friction * max(fz, 1e-3))
            sat = bool(np.any(np.abs(tau_cmd) > 0.98 * self.dyn.p.tau_max))

            if zmp_out:
                zmp_viols += 1
            if fric_out:
                fric_viols += 1
            if sat:
                tau_sats += 1

            chatter = float(np.linalg.norm(tau_app - prev_tau) / cfg.dt) if step > 0 else 0.0
            ee_errs.append(ee_err)
            com_errs.append(com_err)
            torso_errs.append(torso_err)
            chatter_vals.append(chatter)
            tau_norms.append(float(np.linalg.norm(tau_app)))

            # Collect self-supervised residual target from proprioceptive dynamics discrepancy
            if collect_telemetry and (not zmp_out) and (not sat):
                # Dynamics discrepancy: ddq_cmd - ddq_actual indicates unmodeled opposing acceleration
                ddq_disc = ctrl_info["ddq_cmd"] - ddq_actual
                # Self-supervised target residual: current residual + damped discrepancy compensation
                target_res = np.clip(ctrl_info["ddq_res"] + 0.55 * ddq_disc, -12.0, 12.0)
                # Advantage weight favors low tracking error & low torso tilt
                adv = float(np.exp(-6.0 * ee_err - 2.5 * torso_err))
                telemetry.append((ctrl_info["obs"], target_res, adv))

            if record_trace:
                trace["t"].append(t)
                trace["p_ee"].append(phys["p_ee"].tolist())
                trace["p_ee_ref"].append(p_ref.tolist())
                trace["p_com"].append(phys["p_com"].tolist())
                trace["p_zmp"].append(p_zmp)
                trace["theta_torso"].append(phys["theta_torso"])
                trace["tau"].append(tau_app.tolist())
                trace["barrier"].append(ctrl_info["barrier_boost"])

            # Fall termination criterion (severe tip-over, collapse, or sustained liftoff)
            if fz < 10.0:
                liftoff_streak += 1
            else:
                liftoff_streak = 0
            com_out = (phys["p_com"][0] < self.dyn.p.foot_heel - 0.08) or (phys["p_com"][0] > self.dyn.p.foot_toe + 0.08)
            if abs(phys["theta_torso"]) > 0.65 or phys["p_com"][1] < 0.50 or com_out or liftoff_streak >= 4:
                fell = True
                break

            q, dq = q_next, dq_next
            prev_zmp = p_zmp
            prev_tau = tau_app

        n_steps = max(len(ee_errs), 1)
        survival = n_steps / float(steps)
        ee_rmse = float(np.sqrt(np.mean(np.square(ee_errs))))
        com_rmse = float(np.sqrt(np.mean(np.square(com_errs))))
        torso_rmse = float(np.sqrt(np.mean(np.square(torso_errs))))
        zmp_viol_rate = zmp_viols / float(n_steps)
        fric_viol_rate = fric_viols / float(n_steps)
        tau_sat_rate = tau_sats / float(n_steps)
        mean_chatter = float(np.mean(chatter_vals))
        mean_tau = float(np.mean(tau_norms))

        # Structured 5-D diagnostic vector (all normalized roughly in [0, 2+], lower is better)
        d_track = ee_rmse / 0.05
        d_zmp = zmp_viol_rate * 10.0 + com_rmse / 0.06
        d_torque = tau_sat_rate * 5.0 + mean_tau / 120.0
        d_chatter = mean_chatter / 600.0
        d_posture = torso_rmse / 0.15 + (0.0 if not fell else 3.0)

        # Composite scalar fitness (higher is better, max ~ 100)
        if self.penalize_smoothness:
            penalty = (
                26.0 * d_track
                + 20.0 * d_zmp
                + 7.0 * d_torque
                + 6.0 * d_chatter
                + 12.0 * d_posture
                + 15.0 * fric_viol_rate
                + (45.0 * (1.0 - survival) + (25.0 if fell else 0.0))
            )
        else:
            # Naive proxy verifier (Reward-Hacking demo): optimizes EE tracking & survival only,
            # ignoring ZMP margin, torque saturation, and torque chatter!
            penalty = (
                38.0 * d_track
                + 4.0 * d_posture
                + (45.0 * (1.0 - survival) + (25.0 if fell else 0.0))
            )
        fitness = float(100.0 - penalty)

        return {
            "scenario": cfg.name,
            "fitness": fitness,
            "fell": fell,
            "survival": survival,
            "ee_rmse": ee_rmse,
            "com_rmse": com_rmse,
            "torso_rmse": torso_rmse,
            "zmp_viol_rate": zmp_viol_rate,
            "fric_viol_rate": fric_viol_rate,
            "tau_sat_rate": tau_sat_rate,
            "mean_chatter": mean_chatter,
            "mean_tau": mean_tau,
            "diagnostics": np.array([d_track, d_zmp, d_torque, d_chatter, d_posture], dtype=np.float64),
            "telemetry": telemetry,
            "trace": trace,
        }

    def evaluate_suite(
        self,
        harness: WBCHarness,
        suite: list,
        residual_policy: ResidualPolicyNet = None,
        use_residual: bool = True,
        collect_telemetry: bool = False,
    ) -> dict:
        results = []
        all_telemetry = []
        for cfg in suite:
            res = self.rollout_scenario(
                harness, cfg,
                residual_policy=residual_policy,
                use_residual=use_residual,
                collect_telemetry=collect_telemetry,
            )
            results.append(res)
            if collect_telemetry:
                all_telemetry.extend(res["telemetry"])

        mean_fitness = float(np.mean([r["fitness"] for r in results]))
        fall_rate = float(np.mean([1.0 if r["fell"] else 0.0 for r in results]))
        mean_ee_rmse = float(np.mean([r["ee_rmse"] for r in results]))
        mean_zmp_viol = float(np.mean([r["zmp_viol_rate"] for r in results]))
        mean_tau_sat = float(np.mean([r["tau_sat_rate"] for r in results]))
        mean_chatter = float(np.mean([r["mean_chatter"] for r in results]))
        mean_torso = float(np.mean([r["torso_rmse"] for r in results]))
        mean_diag = np.mean([r["diagnostics"] for r in results], axis=0)

        return {
            "fitness": mean_fitness,
            "fall_rate": fall_rate,
            "ee_rmse": mean_ee_rmse,
            "zmp_viol_rate": mean_zmp_viol,
            "tau_sat_rate": mean_tau_sat,
            "mean_chatter": mean_chatter,
            "torso_rmse": mean_torso,
            "diagnostics": mean_diag,
            "per_scenario": results,
            "telemetry": all_telemetry,
        }
