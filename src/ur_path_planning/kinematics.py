"""
Forward kinematics, Jacobian and singularity margins for the UR5e.

Written from scratch with numpy only (no kinematics library).

Model: standard Denavit-Hartenberg parameters published by Universal Robots
for the UR5e. Each joint transform is

    T_i = Rz(q_i) * Tz(d_i) * Tx(a_i) * Rx(alpha_i)

The base frame is the UR controller "base" frame, the same frame that
getActualTCPPose() reports in. So FK(getActualQ()) can be compared directly
with getActualTCPPose() (see `urpp verify-fk`).
"""

from __future__ import annotations

import numpy as np

# UR5e DH parameters (metres, radians). Source: Universal Robots DH table.
UR5E_D = np.array([0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996])
UR5E_A = np.array([0.0, -0.425, -0.3922, 0.0, 0.0, 0.0])
UR5E_ALPHA = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
)


def dh_transform(q: float, d: float, a: float, alpha: float) -> np.ndarray:
    """4x4 transform for one joint: Rz(q) Tz(d) Tx(a) Rx(alpha)."""
    cq, sq = np.cos(q), np.sin(q)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [cq, -sq * ca, sq * sa, a * cq],
            [sq, cq * ca, -cq * sa, a * sq],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


class UR5eKinematics:
    """FK, Jacobian and singularity margins for a UR5e.

    tool_length_m: distance from the flange along the flange z-axis to the
    tool centre point. Must match the TCP set in PolyScope, otherwise
    verify-fk will report an error.
    """

    def __init__(self, tool_length_m: float = 0.0):
        self.d = UR5E_D.copy()
        self.a = UR5E_A.copy()
        self.alpha = UR5E_ALPHA.copy()
        self.tool_length_m = float(tool_length_m)
        self._tool = np.eye(4)
        self._tool[2, 3] = self.tool_length_m
        self._link_t = {}
        self._ca = np.cos(self.alpha)
        self._sa = np.sin(self.alpha)

    # ------------------------------------------------------------------ FK
    def frames(self, q) -> np.ndarray:
        """All frames from base to flange: array (7, 4, 4).

        frames[0] is the base (identity), frames[i] is frame i after joint i.
        frames[6] is the flange.
        """
        q = np.asarray(q, dtype=float)
        cq, sq = np.cos(q), np.sin(q)
        ca, sa = self._ca, self._sa
        A = np.zeros((6, 4, 4))
        A[:, 0, 0] = cq
        A[:, 0, 1] = -sq * ca
        A[:, 0, 2] = sq * sa
        A[:, 0, 3] = self.a * cq
        A[:, 1, 0] = sq
        A[:, 1, 1] = cq * ca
        A[:, 1, 2] = -cq * sa
        A[:, 1, 3] = self.a * sq
        A[:, 2, 1] = sa
        A[:, 2, 2] = ca
        A[:, 2, 3] = self.d
        A[:, 3, 3] = 1.0
        out = np.empty((7, 4, 4))
        out[0] = np.eye(4)
        for i in range(6):
            out[i + 1] = out[i] @ A[i]
        return out

    def fk(self, q) -> np.ndarray:
        """Base -> TCP transform (4x4), tool offset included."""
        return self.frames(q)[6] @ self._tool

    def tcp_position(self, q) -> np.ndarray:
        return self.fk(q)[:3, 3]

    def skeleton_points(self, q, link_samples: int = 3) -> np.ndarray:
        """Points along the arm used for floor and base keep-out checks.

        Returns joint frame origins 1..6, the TCP, and `link_samples`
        evenly spaced points on the upper arm (frame 1 -> 2) and the
        forearm (frame 2 -> 3).
        """
        F = self.frames(q)
        origins = F[1:, :3, 3]  # frames 1..6
        tcp = origins[5] + self.tool_length_m * F[6, :3, 2]
        if link_samples <= 0:
            return np.vstack([origins, tcp])
        t = self._link_t.get(link_samples)
        if t is None:
            t = np.linspace(0.0, 1.0, link_samples + 2)[1:-1, None]
            self._link_t[link_samples] = t
        upper = origins[0] + t * (origins[1] - origins[0])
        fore = origins[1] + t * (origins[2] - origins[1])
        return np.vstack([origins, tcp, upper, fore])

    # ------------------------------------------------------------ Jacobian
    def jacobian(self, q) -> np.ndarray:
        """Geometric Jacobian (6x6) of the TCP in the base frame.

        Rows 0-2: linear velocity, rows 3-5: angular velocity.
        Column i = [z_{i} x (p_tcp - o_{i}), z_{i}] using frames before joint i+1.
        """
        F = self.frames(q)
        p = (F[6] @ self._tool)[:3, 3]
        J = np.zeros((6, 6))
        for i in range(6):
            z = F[i, :3, 2]
            o = F[i, :3, 3]
            J[:3, i] = np.cross(z, p - o)
            J[3:, i] = z
        return J

    def manipulability(self, q) -> float:
        """Yoshikawa manipulability sqrt(det(J J^T)) = |det J| for 6x6."""
        return float(abs(np.linalg.det(self.jacobian(q))))

    # -------------------------------------------------- Singularity margins
    def singularity_margins(self, q) -> dict:
        """Distance to each of the three UR singularity types.

        For the UR geometry, det(J) factorises as
            det J = a2 * a3 * sin(q3) * sin(q5) * S(q)
            S(q)  = a2*cos(q2) + a3*cos(q2+q3) + d5*sin(q2+q3+q4)

        elbow    : |sin(q3)|  -> 0 when the arm is fully stretched or folded
        wrist    : |sin(q5)|  -> 0 when wrist_1 and wrist_3 axes line up
        shoulder : |S(q)| [m] -> 0 when the wrist centre lies on the
                   plane through the base axis and shoulder axis
        (The factorisation is checked against det(J) in the unit tests.)
        """
        q = np.asarray(q, dtype=float)
        s_elbow = abs(np.sin(q[2]))
        s_wrist = abs(np.sin(q[4]))
        S = (
            self.a[1] * np.cos(q[1])
            + self.a[2] * np.cos(q[1] + q[2])
            + self.d[4] * np.sin(q[1] + q[2] + q[3])
        )
        return {"elbow": float(s_elbow), "wrist": float(s_wrist), "shoulder": float(abs(S))}


# ---------------------------------------------------------------- helpers
def rotvec_to_matrix(rv) -> np.ndarray:
    """Axis-angle vector (UR pose rx, ry, rz) -> 3x3 rotation (Rodrigues)."""
    rv = np.asarray(rv, dtype=float)
    theta = np.linalg.norm(rv)
    if theta < 1e-12:
        return np.eye(3)
    k = rv / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def ur_pose_to_matrix(pose) -> np.ndarray:
    """UR pose [x, y, z, rx, ry, rz] -> 4x4 transform."""
    T = np.eye(4)
    T[:3, :3] = rotvec_to_matrix(pose[3:6])
    T[:3, 3] = pose[:3]
    return T


def rotation_angle_between(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Angle (rad) of the relative rotation Ra^T Rb."""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


if __name__ == "__main__":
    # Quick self-check: python -m ur_path_planning.kinematics
    kin = UR5eKinematics()
    q0 = np.zeros(6)
    print("TCP at q=0 (expect about [-0.817, -0.233, 0.063]):", np.round(kin.tcp_position(q0), 4))
    q = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
    print("TCP at ready:", np.round(kin.tcp_position(q), 4))
    print("Margins at ready:", kin.singularity_margins(q))
