"""
Whole-Body Controller (QP-WBC) + Parameterized Control Harness + Neural Residual Policy.

Key RSI Design:
  - Control Harness H: encodes task-priority weights, impedance gains, and a dynamic
    ZMP Control-Barrier Reweighting rule (shifts authority from EE tracking to CoM
    stabilization smoothly as ZMP approaches the foot support polygon boundary).
  - Neural Residual Policy pi_theta(s): lightweight PyTorch MLP predicting bounded
    joint-space acceleration residuals to compensate for unmodeled payload mass,
    unmodeled friction, and external disturbances.
"""

from dataclasses import dataclass, field
import copy
import numpy as np
import torch
import torch.nn as nn

from .robot_dynamics import PlanarHumanoidDynamics


# Parameter vector specification for the Control Harness (12 dims, normalized in [0, 1] or log-space)
HARNESS_SPEC = [
    # (name, min_val, max_val, is_log)
    ("w_ee",       1.0,   400.0, True),   # End-effector tracking weight
    ("w_com",      5.0,   600.0, True),   # CoM stabilization weight
    ("w_torso",    0.5,   150.0, True),   # Torso uprightness weight
    ("w_posture",  0.05,   25.0, True),   # Joint posture regularization weight
    ("w_tau",      1e-5,   1e-1, True),   # Torque effort regularization weight
    ("kp_ee",     20.0,   350.0, True),   # EE proportional gain
    ("kd_ee",      4.0,    60.0, True),   # EE derivative gain
    ("kp_com",    20.0,   320.0, True),   # CoM proportional gain
    ("kd_com",     5.0,    60.0, True),   # CoM derivative gain
    ("kp_torso",  15.0,   200.0, True),   # Torso pitch PD gain
    ("alpha_zmp",  0.0,    12.0, False),  # ZMP barrier adaptive reweighting strength
    ("zmp_margin", 0.015,  0.075, False), # ZMP safety margin threshold (m)
]


@dataclass
class WBCHarness:
    """Parameterized Whole-Body Control Harness H_k."""
    w_ee: float = 40.0
    w_com: float = 45.0
    w_torso: float = 10.0
    w_posture: float = 1.5
    w_tau: float = 5e-4
    kp_ee: float = 75.0
    kd_ee: float = 14.0
    kp_com: float = 65.0
    kd_com: float = 14.0
    kp_torso: float = 45.0
    alpha_zmp: float = 0.5
    zmp_margin: float = 0.030

    def to_normalized_vector(self) -> np.ndarray:
        """Map harness parameters into [0, 1]^12 for optimization & credit assignment."""
        vec = np.zeros(len(HARNESS_SPEC), dtype=np.float64)
        for i, (name, lo, hi, is_log) in enumerate(HARNESS_SPEC):
            val = float(getattr(self, name))
            if is_log:
                vec[i] = (np.log(val) - np.log(lo)) / (np.log(hi) - np.log(lo))
            else:
                vec[i] = (val - lo) / (hi - lo)
        return np.clip(vec, 0.0, 1.0)

    @classmethod
    def from_normalized_vector(cls, vec: np.ndarray) -> "WBCHarness":
        vec = np.clip(vec, 0.0, 1.0)
        kwargs = {}
        for i, (name, lo, hi, is_log) in enumerate(HARNESS_SPEC):
            u = float(vec[i])
            if is_log:
                kwargs[name] = float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))
            else:
                kwargs[name] = float(lo + u * (hi - lo))
        return cls(**kwargs)

    def copy(self) -> "WBCHarness":
        return copy.deepcopy(self)

    def to_dict(self) -> dict:
        return {name: float(getattr(self, name)) for name, _, _, _ in HARNESS_SPEC}


class ResidualPolicyNet(nn.Module):
    """
    Lightweight PyTorch Residual Acceleration Policy pi_theta(s).
    Input (16 dims):
      - q - q_nom (5)
      - dq (5)
      - ee_err (2)
      - com_x_err (1)
      - v_com_x (1)
      - theta_torso (1)
      - prev_zmp_norm (1)
    Output (5 dims): bounded joint acceleration residual ddq_res in [-12, +12] rad/s^2.
    """

    def __init__(self, obs_dim: int = 16, act_dim: int = 5, hidden_dim: int = 64, max_res: float = 12.0):
        super().__init__()
        self.max_res = max_res
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        # Initialize output layer near zero so initial residual policy does not destabilize WBC
        nn.init.uniform_(self.net[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.max_res * torch.tanh(self.net(x))

    def act_np(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
            return self.forward(t).squeeze(0).numpy().astype(np.float64)


class QPWholeBodyController:
    """
    Real-time Inverse-Dynamics QP Whole-Body Controller with Adaptive ZMP Barrier
    and Optional Neural Residual Compensation.

    Note: Uses the NOMINAL dynamics model (zero payload, nominal damping) internally,
    creating a realistic model-plant mismatch under unknown payloads/pushes.
    """

    def __init__(
        self,
        dynamics: PlanarHumanoidDynamics,
        harness: WBCHarness,
        residual_policy: ResidualPolicyNet = None,
        use_residual: bool = True,
    ):
        self.dyn = dynamics
        self.h = harness
        self.policy = residual_policy
        self.use_residual = use_residual and (residual_policy is not None)
        self.q_nom, _ = self.dyn.default_standing_pose()
        self.kin_nom = self.dyn.forward_kinematics(self.q_nom, np.zeros(5), payload_mass=0.0)
        self.p_com_ref = np.array([0.03, self.kin_nom["p_com"][1]], dtype=np.float64)

    def build_obs(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        p_ee_ref: np.ndarray,
        kin: dict,
        prev_zmp: float,
    ) -> np.ndarray:
        ee_err = p_ee_ref - kin["p_ee"]
        com_x_err = self.p_com_ref[0] - kin["p_com"][0]
        foot_half = 0.5 * (self.dyn.p.foot_toe - self.dyn.p.foot_heel)
        foot_mid = 0.5 * (self.dyn.p.foot_toe + self.dyn.p.foot_heel)
        zmp_norm = np.clip((prev_zmp - foot_mid) / foot_half, -2.0, 2.0)
        obs = np.concatenate([
            q - self.q_nom,
            dq * 0.25,
            ee_err * 3.0,
            np.array([com_x_err * 5.0, kin["v_com"][0] * 1.5, kin["theta_torso"] * 2.0, zmp_norm]),
        ])
        return obs

    def compute_control(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        p_ee_ref: np.ndarray,
        v_ee_ref: np.ndarray,
        a_ee_ref: np.ndarray,
        prev_zmp: float = 0.03,
    ):
        """
        Solve the weighted inverse-dynamics WBC QP:
          min_{ddq} w_ee_eff * ||J_ee*ddq + Jdot_ee*dq - a_ee_cmd||^2
                  + w_com_eff * ||J_com*ddq + Jdot_com*dq - a_com_cmd||^2
                  + w_torso * ||J_th*ddq - a_th_cmd||^2
                  + w_posture * ||ddq - ddq_post_cmd||^2
                  + w_tau * ||M_nom*ddq + h_nom||^2
        """
        kin = self.dyn.forward_kinematics(q, dq, payload_mass=0.0)
        jdot_ee, jdot_com = self.dyn.jacobian_dots(q, dq, payload_mass=0.0)

        # Task-space desired accelerations (PD + feedforward)
        a_ee_cmd = (
            a_ee_ref
            + self.h.kp_ee * (p_ee_ref - kin["p_ee"])
            + self.h.kd_ee * (v_ee_ref - kin["v_ee"])
        )
        a_com_cmd = (
            self.h.kp_com * (self.p_com_ref - kin["p_com"])
            + self.h.kd_com * (0.0 - kin["v_com"])
        )
        kd_torso = 2.0 * np.sqrt(max(self.h.kp_torso, 1.0)) * 0.75
        a_torso_cmd = -self.h.kp_torso * kin["theta_torso"] - kd_torso * kin["dtheta_torso"]
        ddq_post_cmd = 18.0 * (self.q_nom - q) - 5.0 * dq

        # Adaptive DCM (Divergent Component of Motion / Capture Point) Control-Barrier Reweighting
        # xi = x_com + v_com_x / omega_0 (continuous state -> zero algebraic chatter!)
        omega_0 = np.sqrt(self.dyn.p.g / max(kin["p_com"][1], 0.35))
        xi_dcm = kin["p_com"][0] + kin["v_com"][0] / omega_0
        dist_heel = xi_dcm - self.dyn.p.foot_heel
        dist_toe = self.dyn.p.foot_toe - xi_dcm
        dcm_clearance = min(dist_heel, dist_toe)
        # Smooth barrier activation when DCM clearance < zmp_margin
        violation_depth = max(0.0, self.h.zmp_margin - dcm_clearance) / max(self.h.zmp_margin, 1e-3)
        barrier_boost = 1.0 + self.h.alpha_zmp * (violation_depth ** 2)

        w_com_eff = self.h.w_com * barrier_boost
        w_ee_eff = self.h.w_ee / (1.0 + 0.5 * self.h.alpha_zmp * (violation_depth ** 2))

        # Nominal dynamics for torque regularization and inverse dynamics
        M_nom = self.dyn.mass_matrix(q, payload_mass=0.0)
        c_nom = self.dyn.coriolis_vector(q, dq, payload_mass=0.0)
        g_nom = self.dyn.gravity_vector(q, payload_mass=0.0)
        h_nom = c_nom + g_nom

        J_ee = kin["J_ee"]
        J_com = kin["J_com"]
        J_th = np.array([[1.0, 1.0, 1.0, 0.0, 0.0]], dtype=np.float64)

        # Dynamically-consistent ZMP Barrier term inside the QP normal equations:
        # Keeps ankle torque tau_0 = M_nom[0,:] @ ddq + h_nom[0] near safe support center
        fz_est = float(np.sum(self.dyn.p.masses)) * self.dyn.p.g
        foot_mid = 0.5 * (self.dyn.p.foot_heel + self.dyn.p.foot_toe)
        tau0_center = -foot_mid * fz_est
        w_zmp_qp = 5e-4 * (self.h.alpha_zmp * (0.1 + violation_depth ** 2))
        m0 = M_nom[0:1, :]  # (1, 5)

        # Assemble normal equations H * ddq = rhs (closed-form QP optimum)
        H = (
            w_ee_eff * (J_ee.T @ J_ee)
            + w_com_eff * (J_com.T @ J_com)
            + self.h.w_torso * (J_th.T @ J_th)
            + self.h.w_posture * np.eye(5)
            + self.h.w_tau * (M_nom.T @ M_nom)
            + w_zmp_qp * (m0.T @ m0)
            + 1e-4 * np.eye(5)
        )
        rhs = (
            w_ee_eff * (J_ee.T @ (a_ee_cmd - jdot_ee))
            + w_com_eff * (J_com.T @ (a_com_cmd - jdot_com))
            + self.h.w_torso * (J_th.T @ np.array([a_torso_cmd]))
            + self.h.w_posture * ddq_post_cmd
            - self.h.w_tau * (M_nom.T @ h_nom)
            + w_zmp_qp * (m0.T @ np.array([tau0_center - h_nom[0]]))
        )
        ddq_qp = np.linalg.solve(H, rhs)

        # Neural Residual Policy Compensation
        obs = self.build_obs(q, dq, p_ee_ref, kin, prev_zmp)
        ddq_res = np.zeros(5, dtype=np.float64)
        if self.use_residual:
            ddq_res = self.policy.act_np(obs)

        ddq_cmd = ddq_qp + ddq_res
        tau_cmd = M_nom @ ddq_cmd + h_nom

        return tau_cmd, {
            "obs": obs,
            "ddq_qp": ddq_qp,
            "ddq_res": ddq_res,
            "ddq_cmd": ddq_cmd,
            "barrier_boost": barrier_boost,
        }
