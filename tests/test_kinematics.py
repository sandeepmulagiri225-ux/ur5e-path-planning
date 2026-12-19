import numpy as np

from ur_path_planning.kinematics import UR5eKinematics, rotvec_to_matrix, ur_pose_to_matrix


def test_fk_zero_pose_known_position():
    # At q = 0 the UR5e TCP (no tool) is at (a2 + a3, -(d4 + d6), d1 - d5).
    kin = UR5eKinematics()
    p = kin.tcp_position(np.zeros(6))
    assert np.allclose(p, [-0.425 - 0.3922, -(0.1333 + 0.0996), 0.1625 - 0.0997], atol=1e-9)


def test_tool_length_moves_tcp_along_flange_z():
    q = np.array([0.3, -1.2, 1.1, -1.4, -1.5, 0.7])
    T0 = UR5eKinematics(0.0).fk(q)
    T1 = UR5eKinematics(0.15).fk(q)
    assert np.allclose(T1[:3, 3], T0[:3, 3] + 0.15 * T0[:3, 2], atol=1e-12)


def test_fk_rotation_is_orthonormal():
    kin = UR5eKinematics()
    rng = np.random.default_rng(1)
    for _ in range(20):
        R = kin.fk(rng.uniform(-np.pi, np.pi, 6))[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)


def test_jacobian_linear_part_matches_finite_difference():
    kin = UR5eKinematics(0.1)
    rng = np.random.default_rng(2)
    eps = 1e-7
    for _ in range(10):
        q = rng.uniform(-np.pi, np.pi, 6)
        J = kin.jacobian(q)
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = eps
            num = (kin.tcp_position(q + dq) - kin.tcp_position(q - dq)) / (2 * eps)
            assert np.allclose(J[:3, i], num, atol=1e-6)


def test_jacobian_angular_part_matches_finite_difference():
    kin = UR5eKinematics()
    q = np.array([0.4, -1.0, 1.3, -0.8, 0.9, 0.2])
    J = kin.jacobian(q)
    eps = 1e-7
    R0 = kin.fk(q)[:3, :3]
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        dR = (kin.fk(q + dq)[:3, :3] - R0) / eps
        W = dR @ R0.T  # skew(omega)
        omega = np.array([W[2, 1], W[0, 2], W[1, 0]])
        assert np.allclose(J[3:, i], omega, atol=1e-5)


def test_det_factorisation_matches_singularity_margins():
    kin = UR5eKinematics(0.05)
    rng = np.random.default_rng(3)
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 6)
        m = kin.singularity_margins(q)
        expected = abs(kin.a[1] * kin.a[2]) * m["elbow"] * m["wrist"] * m["shoulder"]
        assert np.isclose(abs(np.linalg.det(kin.jacobian(q))), expected, rtol=1e-9, atol=1e-14)


def test_known_singular_configurations():
    kin = UR5eKinematics()
    assert kin.singularity_margins([0.1, -1.0, 0.0, -1.0, 1.0, 0.0])["elbow"] < 1e-12
    assert kin.singularity_margins([0.1, -1.0, 1.0, -1.0, 0.0, 0.0])["wrist"] < 1e-12


def test_rotvec_roundtrip():
    rv = np.array([0.3, -1.1, 0.7])
    R = rotvec_to_matrix(rv)
    assert np.allclose(R.T @ R, np.eye(3))
    theta = np.linalg.norm(rv)
    assert np.isclose(np.arccos((np.trace(R) - 1) / 2), theta)
    T = ur_pose_to_matrix([0.1, 0.2, 0.3, *rv])
    assert np.allclose(T[:3, 3], [0.1, 0.2, 0.3])
