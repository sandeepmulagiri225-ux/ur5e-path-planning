import dataclasses

import numpy as np
import pytest

from ur_path_planning.planners import PLANNERS
from ur_path_planning.planners.base import singularity_region_mismatch
from ur_path_planning.postprocess import densify, path_metrics, shortcut_path

from conftest import LEFT, READY, WRIST_FLIPPED

ALL = list(PLANNERS)


def _check_path(path, start, goal, checker):
    assert np.allclose(path[0], start)
    assert np.allclose(path[-1], goal)
    ok, bad = checker.path_valid(path)
    assert ok, f"segment {bad} invalid"


@pytest.mark.parametrize("name", ALL)
def test_plans_ready_to_left(name, cfg, checker):
    res = PLANNERS[name](READY, LEFT, checker, cfg.planning, np.random.default_rng(0))
    assert res.success, res.message
    _check_path(res.path, READY, LEFT, checker)
    assert res.n_checks > 0


@pytest.mark.parametrize("name", ["rrt", "rrt_connect", "rrt_star"])
def test_sampling_planners_without_direct_edge(name, cfg, checker):
    ps = dataclasses.replace(cfg.planning, try_direct_first=False, rrt_star_iterations=1500)
    res = PLANNERS[name](READY, LEFT, checker, ps, np.random.default_rng(1))
    assert res.success, res.message
    _check_path(res.path, READY, LEFT, checker)
    assert len(res.path) > 2


@pytest.mark.parametrize("name", ALL)
def test_start_equals_goal(name, cfg, checker):
    res = PLANNERS[name](READY, READY, checker, cfg.planning, np.random.default_rng(0))
    assert res.success
    assert np.allclose(res.path[0], READY) and np.allclose(res.path[-1], READY)


@pytest.mark.parametrize("name", ALL)
def test_invalid_goal_reports_failure(name, cfg, checker):
    bad = np.array([0.0, -1.57, 0.0, -1.57, 0.0, 0.0])  # singular
    res = PLANNERS[name](READY, bad, checker, cfg.planning, np.random.default_rng(0))
    assert not res.success
    assert "goal invalid" in res.message


@pytest.mark.parametrize("name", ALL)
def test_disconnected_region_fails_fast(name, cfg, checker):
    assert singularity_region_mismatch(READY, WRIST_FLIPPED, checker)
    res = PLANNERS[name](READY, WRIST_FLIPPED, checker, cfg.planning, np.random.default_rng(0))
    assert not res.success
    assert "no singularity-free path" in res.message
    assert res.time_s < 1e-6 or res.iterations == 0


def test_astar_deterministic(cfg, checker):
    a = PLANNERS["astar"](READY, LEFT, checker, cfg.planning)
    b = PLANNERS["astar"](READY, LEFT, checker, cfg.planning)
    assert np.array_equal(a.path, b.path)


def test_rrt_star_not_longer_than_rrt_on_average(cfg, checker):
    ps = dataclasses.replace(cfg.planning, try_direct_first=False, rrt_star_iterations=2000)
    lr, ls = [], []
    for s in range(3):
        r = PLANNERS["rrt"](READY, LEFT, checker, ps, np.random.default_rng(s))
        st = PLANNERS["rrt_star"](READY, LEFT, checker, ps, np.random.default_rng(s))
        lr.append(path_metrics(r.path, checker.kin, checker)["joint_length_rad"])
        ls.append(path_metrics(st.path, checker.kin, checker)["joint_length_rad"])
    assert np.mean(ls) <= np.mean(lr)


def test_shortcut_keeps_validity_and_endpoints(cfg, checker):
    ps = dataclasses.replace(cfg.planning, try_direct_first=False)
    res = PLANNERS["rrt"](READY, LEFT, checker, ps, np.random.default_rng(4))
    sm = shortcut_path(res.path, checker, 200, np.random.default_rng(0))
    _check_path(sm, READY, LEFT, checker)
    assert len(sm) <= len(res.path)


def test_densify_step_bound():
    p = np.array([np.zeros(6), np.full(6, 1.0)])
    d = densify(p, 0.1)
    assert np.max(np.abs(np.diff(d, axis=0))) <= 0.1 + 1e-12
    assert np.allclose(d[-1], p[-1])
