"""
Exact 5-DOF Planar Humanoid Rigid-Body Dynamics for Whole-Body Control (WBC).

Chain topology (anchored at stance ankle joint on the ground, foot length L_foot = 0.26 m):
  Joint 0 (q0): Ankle pitch    (angle of shin from vertical +z)
  Joint 1 (q1): Knee pitch     (relative angle of thigh from shin)
  Joint 2 (q2): Hip pitch      (relative angle of torso from thigh)
  Joint 3 (q3): Shoulder pitch (relative angle of upper arm from torso)
  Joint 4 (q4): Elbow pitch    (relative angle of forearm from upper arm)

World frame: x horizontal (forward +), z vertical (upward +).
Ankle is at (0, 0). Foot support polygon is x in [-0.10, +0.16] m (heel to toe).
Uses exact closed-form analytical Euler-Lagrange equations in absolute-angle coordinates.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class RobotParams:
    # Link lengths (m): shin, thigh, torso, upper_arm, forearm
    lengths: np.ndarray = None
    # Link masses (kg)
    masses: np.ndarray = None
    # Link CoM fractions along each link
    com_fracs: np.ndarray = None
    # Link rotational inertias about link CoM (kg*m^2)
    inertias: np.ndarray = None
    # Joint torque limits (N*m)
    tau_max: np.ndarray = None
    # Joint angle limits (rad)
    q_min: np.ndarray = None
    q_max: np.ndarray = None
    # Viscous joint damping (N*m*s/rad)
    damping: np.ndarray = None
    # Foot geometry & friction
    foot_heel: float = -0.10
    foot_toe: float = 0.16
    mu_friction: float = 0.70
    g: float = 9.81

    def __post_init__(self):
        if self.lengths is None:
            self.lengths = np.array([0.42, 0.42, 0.48, 0.32, 0.30], dtype=np.float64)
        if self.masses is None:
            self.masses = np.array([4.5, 8.0, 26.0, 3.0, 2.5], dtype=np.float64)
        if self.com_fracs is None:
            self.com_fracs = np.array([0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
        if self.inertias is None:
            self.inertias = (1.0 / 12.0) * self.masses * (self.lengths ** 2)
        if self.tau_max is None:
            self.tau_max = np.array([160.0, 180.0, 140.0, 80.0, 60.0], dtype=np.float64)
        if self.q_min is None:
            self.q_min = np.array([-0.65, -0.05, -1.20, 0.40, -2.50], dtype=np.float64)
        if self.q_max is None:
            self.q_max = np.array([0.65, 1.55, 1.20, 3.20, 0.20], dtype=np.float64)
        if self.damping is None:
            self.damping = np.array([1.2, 1.2, 1.0, 0.5, 0.4], dtype=np.float64)


class PlanarHumanoidDynamics:
    """Analytical Euler-Lagrange rigid-body dynamics for a 5-DOF planar humanoid."""

    def __init__(self, params: RobotParams = None):
        self.p = params if params is not None else RobotParams()
        self.nq = 5
        # Lower-triangular cumulative sum matrix: theta = T_tril @ q
        self.T_tril = np.tril(np.ones((self.nq, self.nq), dtype=np.float64))
        self._A_cache = {}

    def _inertia_coeff_matrix(self, payload_mass: float) -> np.ndarray:
        """
        Precompute constant symmetric matrix A (5x5) such that in absolute angles theta:
          M_theta[i, j] = A[i, j] * cos(theta_i - theta_j)
          c_theta[i]    = sum_j A[i, j] * sin(theta_i - theta_j) * dtheta_j^2
        """
        key = round(float(payload_mass), 6)
        if key in self._A_cache:
            return self._A_cache[key]

        L = self.p.lengths
        m = self.p.masses
        cf = self.p.com_fracs
        I = self.p.inertias
        n = self.nq

        A = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            # Mass strictly distal to link i (including payload at EE)
            m_above_i = float(np.sum(m[i + 1:])) + payload_mass
            A[i, i] = I[i] + m[i] * ((cf[i] * L[i]) ** 2) + m_above_i * (L[i] ** 2)
            for j in range(i + 1, n):
                m_above_j = float(np.sum(m[j + 1:])) + payload_mass
                # Coupling between segment i (length L[i]) and link j + distal masses
                coeff = L[i] * (m[j] * cf[j] * L[j] + m_above_j * L[j])
                A[i, j] = coeff
                A[j, i] = coeff

        self._A_cache[key] = A
        return A

    def _link_kinematics(self, q: np.ndarray, payload_mass: float = 0.0):
        L = self.p.lengths
        cf = self.p.com_fracs
        m = self.p.masses
        theta = np.cumsum(q)
        s = np.sin(theta)
        c = np.cos(theta)

        joints = np.zeros((self.nq + 1, 2), dtype=np.float64)
        joints[1:, 0] = np.cumsum(L * s)
        joints[1:, 1] = np.cumsum(L * c)

        coms = np.zeros((self.nq, 2), dtype=np.float64)
        coms[:, 0] = joints[:-1, 0] + (L * cf) * s
        coms[:, 1] = joints[:-1, 1] + (L * cf) * c

        # Vectorized EE Jacobian: J_ee[:, j] = sum_{k>=j} [L_k cos(th_k), -L_k sin(th_k)]
        Lc = L * c
        Ls = L * s
        J_ee = np.zeros((2, self.nq), dtype=np.float64)
        J_ee[0] = np.cumsum(Lc[::-1])[::-1]
        J_ee[1] = -np.cumsum(Ls[::-1])[::-1]

        # Torso CoM Jacobian (link 2)
        J_torso = np.zeros((2, self.nq), dtype=np.float64)
        w_torso = np.array([L[0], L[1], cf[2] * L[2], 0.0, 0.0])
        J_torso[0] = np.cumsum((w_torso * c)[::-1])[::-1]
        J_torso[1] = -np.cumsum((w_torso * s)[::-1])[::-1]

        # Whole-body CoM and Jacobian
        total_mass = float(np.sum(m) + payload_mass)
        p_com = (m @ coms + payload_mass * joints[self.nq]) / total_mass

        # Coefficient of segment k in whole-body CoM: m_k * cf_k * L_k + (sum_{r>k} m_r + payload) * L_k
        seg_w = np.zeros(self.nq, dtype=np.float64)
        for k in range(self.nq):
            m_above = float(np.sum(m[k + 1:])) + payload_mass
            seg_w[k] = (m[k] * cf[k] + m_above) * L[k] / total_mass

        J_com = np.zeros((2, self.nq), dtype=np.float64)
        J_com[0] = np.cumsum((seg_w * c)[::-1])[::-1]
        J_com[1] = -np.cumsum((seg_w * s)[::-1])[::-1]

        return {
            "theta": theta,
            "s": s,
            "c": c,
            "joints": joints,
            "coms": coms,
            "J_ee": J_ee,
            "J_torso": J_torso,
            "p_ee": joints[self.nq].copy(),
            "p_com": p_com,
            "J_com": J_com,
            "total_mass": total_mass,
            "seg_w": seg_w,
        }

    def forward_kinematics(self, q: np.ndarray, dq: np.ndarray, payload_mass: float = 0.0):
        kin = self._link_kinematics(q, payload_mass=payload_mass)
        kin["v_ee"] = kin["J_ee"] @ dq
        kin["v_com"] = kin["J_com"] @ dq
        kin["theta_torso"] = float(kin["theta"][2])
        kin["dtheta_torso"] = float(dq[0] + dq[1] + dq[2])
        return kin

    def jacobian_dots(self, q: np.ndarray, dq: np.ndarray, payload_mass: float = 0.0):
        L = self.p.lengths
        m = self.p.masses
        cf = self.p.com_fracs
        theta = np.cumsum(q)
        dtheta = np.cumsum(dq)
        s = np.sin(theta)
        c = np.cos(theta)
        dt2 = dtheta ** 2

        jdot_dq_ee = np.array([
            -float(np.sum(L * s * dt2)),
            -float(np.sum(L * c * dt2)),
        ], dtype=np.float64)

        total_mass = float(np.sum(m) + payload_mass)
        seg_w = np.zeros(self.nq, dtype=np.float64)
        for k in range(self.nq):
            m_above = float(np.sum(m[k + 1:])) + payload_mass
            seg_w[k] = (m[k] * cf[k] + m_above) * L[k] / total_mass

        jdot_dq_com = np.array([
            -float(np.sum(seg_w * s * dt2)),
            -float(np.sum(seg_w * c * dt2)),
        ], dtype=np.float64)

        return jdot_dq_ee, jdot_dq_com

    def mass_matrix(self, q: np.ndarray, payload_mass: float = 0.0) -> np.ndarray:
        theta = np.cumsum(q)
        A = self._inertia_coeff_matrix(payload_mass)
        diff = theta[:, None] - theta[None, :]
        M_th = A * np.cos(diff)
        return self.T_tril.T @ M_th @ self.T_tril

    def coriolis_vector(self, q: np.ndarray, dq: np.ndarray, payload_mass: float = 0.0) -> np.ndarray:
        theta = np.cumsum(q)
        dtheta = np.cumsum(dq)
        A = self._inertia_coeff_matrix(payload_mass)
        diff = theta[:, None] - theta[None, :]
        c_th = (A * np.sin(diff)) @ (dtheta ** 2)
        return self.T_tril.T @ c_th

    def gravity_vector(self, q: np.ndarray, payload_mass: float = 0.0) -> np.ndarray:
        kin = self._link_kinematics(q, payload_mass=payload_mass)
        return kin["total_mass"] * self.p.g * kin["J_com"][1, :]

    def forward_dynamics(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        tau: np.ndarray,
        payload_mass: float = 0.0,
        f_ext_torso: np.ndarray = None,
        damping_scale: float = 1.0,
    ):
        M = self.mass_matrix(q, payload_mass=payload_mass)
        c_vec = self.coriolis_vector(q, dq, payload_mass=payload_mass)
        g_vec = self.gravity_vector(q, payload_mass=payload_mass)
        kin = self._link_kinematics(q, payload_mass=payload_mass)

        tau_ext = np.zeros(self.nq, dtype=np.float64)
        if f_ext_torso is not None:
            tau_ext = kin["J_torso"].T @ f_ext_torso

        tau_damp = damping_scale * self.p.damping * dq
        rhs = tau + tau_ext - c_vec - g_vec - tau_damp
        ddq = np.linalg.solve(M + 1e-6 * np.eye(self.nq), rhs)

        _, jdot_dq_com = self.jacobian_dots(q, dq, payload_mass=payload_mass)
        a_com = kin["J_com"] @ ddq + jdot_dq_com
        m_tot = kin["total_mass"]

        fx_ext = float(f_ext_torso[0]) if f_ext_torso is not None else 0.0
        fz_ext = float(f_ext_torso[1]) if f_ext_torso is not None else 0.0

        f_grf_x = m_tot * a_com[0] - fx_ext
        f_grf_z = m_tot * (a_com[1] + self.p.g) - fz_ext

        if f_grf_z > 5.0:
            p_zmp = float(-tau[0] / f_grf_z)
        else:
            p_zmp = float(np.sign(-tau[0]) * 1.0)

        return ddq, {
            "f_grf_x": float(f_grf_x),
            "f_grf_z": float(f_grf_z),
            "p_zmp": p_zmp,
            "a_com": a_com,
            "p_com": kin["p_com"],
            "p_ee": kin["p_ee"],
            "theta_torso": float(kin["theta"][2]),
        }

    def step_rk4(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        tau: np.ndarray,
        dt: float,
        payload_mass: float = 0.0,
        f_ext_torso: np.ndarray = None,
        damping_scale: float = 1.0,
    ):
        """2-substep semi-implicit Euler integration (250 Hz physics, symplectic & fast)."""
        tau_clipped = np.clip(tau, -self.p.tau_max, self.p.tau_max)
        q_cur = q
        dq_cur = dq
        sub_dt = 0.5 * dt
        info = None
        for _ in range(2):
            ddq, info = self.forward_dynamics(
                q_cur, dq_cur, tau_clipped,
                payload_mass=payload_mass,
                f_ext_torso=f_ext_torso,
                damping_scale=damping_scale,
            )
            dq_cur = dq_cur + sub_dt * ddq
            q_cur = q_cur + sub_dt * dq_cur
            below = q_cur < self.p.q_min
            above = q_cur > self.p.q_max
            if np.any(below) or np.any(above):
                q_cur = np.clip(q_cur, self.p.q_min, self.p.q_max)
                dq_cur = dq_cur.copy()
                dq_cur[below] = np.maximum(dq_cur[below], 0.0)
                dq_cur[above] = np.minimum(dq_cur[above], 0.0)

        info["tau_applied"] = tau_clipped
        return q_cur, dq_cur, info

    def default_standing_pose(self):
        """Balanced humanoid standing posture with arm poised forward in front of chest."""
        # theta = [-0.14, +0.16, 0.0 (upright torso), +2.45 (upper arm down-forward), +1.20 (forearm forward)]
        q0 = np.array([-0.14, 0.30, -0.16, 2.45, -1.25], dtype=np.float64)
        dq0 = np.zeros(self.nq, dtype=np.float64)
        return q0, dq0
