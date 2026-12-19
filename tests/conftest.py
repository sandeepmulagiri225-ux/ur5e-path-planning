import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ur_path_planning.config import load_config  # noqa: E402
from ur_path_planning.kinematics import UR5eKinematics  # noqa: E402
from ur_path_planning.validity import ValidityChecker  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture()
def kin(cfg):
    return UR5eKinematics(cfg.tool_length_m)


@pytest.fixture()
def checker(cfg, kin):
    return ValidityChecker(kin, cfg.limits, cfg.planning.edge_resolution)


# Two valid poses in the same singularity-free region, not directly connectable
# is not required; the planners must handle both cases.
READY = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
LEFT = np.array([1.57, -1.2, 1.4, -1.77, -1.57, 0.0])
WRIST_FLIPPED = np.array([0.0, -1.57, 1.57, -1.57, 1.57, 0.0])
