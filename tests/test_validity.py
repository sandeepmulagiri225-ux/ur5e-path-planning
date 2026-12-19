import dataclasses

import numpy as np
import pytest

from ur_path_planning.config import load_config
from ur_path_planning.validity import ValidityChecker, _bisection_order

from conftest import READY


def test_ready_pose_valid(checker):
    assert checker.is_valid(READY)
    assert checker.report(READY).valid


def test_upright_pose_is_singular(checker):
    upright = np.array([0.0, -1.57, 0.0, -1.57, 0.0, 0.0])
    r = checker.report(upright)
    assert not r.valid
    assert any("elbow" in x for x in r.reasons)
    assert any("wrist" in x for x in r.reasons)
    assert not checker.is_valid(upright)


def test_joint_limit_violation(checker):
    q = READY.copy()
    q[2] = 3.3  # elbow beyond +pi
    assert not checker.is_valid(q)


def test_floor_violation(checker):
    # Shoulder lift pointing the upper arm down into the floor.
    q = np.array([0.0, 0.8, 0.5, -1.5, -1.57, 0.0])
    r = checker.report(q)
    assert not r.valid and any("floor" in x for x in r.reasons)


def test_report_and_is_valid_agree(checker):
    rng = np.random.default_rng(0)
    lo, hi = checker.limits.lower(), checker.limits.upper()
    for _ in range(500):
        q = rng.uniform(lo, hi)
        assert checker.is_valid(q) == checker.report(q).valid


def test_edge_valid_detects_singular_crossing(checker):
    a = READY.copy()
    b = READY.copy()
    b[4] = 1.57  # q5 from -1.57 to +1.57 crosses q5 = 0 (wrist singularity)
    assert checker.is_valid(a) and checker.is_valid(b)
    assert not checker.edge_valid(a, b)


def test_bisection_order_covers_all_interior_indices():
    for n in range(1, 40):
        order = _bisection_order(n)
        assert sorted(order) == list(range(1, n))


def test_check_counter(checker):
    checker.reset_counter()
    checker.is_valid(READY)
    checker.is_valid(READY)
    assert checker.n_checks == 2


def test_config_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("does/not/exist.yaml")


def test_safety_hash_changes_with_limits(cfg):
    other = dataclasses.replace(cfg, limits=dataclasses.replace(cfg.limits, clearance_m=0.1))
    assert other.safety_hash() != cfg.safety_hash()


def test_keepout_can_be_disabled(cfg, kin):
    limits = dataclasses.replace(cfg.limits, base_keepout_radius_m=0.0)
    c = ValidityChecker(kin, limits)
    assert c.is_valid(READY)
