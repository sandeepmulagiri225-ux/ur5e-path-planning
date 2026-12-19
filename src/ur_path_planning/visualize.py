"""
Show a plan in the browser with viser: the UR5e model animates along the
path and the TCP trace is drawn as a line.

Only for visualisation. The URDF model is not used for any kinematics;
FK for the TCP trace comes from kinematics.py.

Needs: pip install viser robot_descriptions yourdfpy
Open the printed URL (default http://localhost:8080).
"""

from __future__ import annotations

import time

import numpy as np

from .kinematics import UR5eKinematics
from .postprocess import densify

# The URDF's base_link is rotated 180 deg about z relative to the UR
# controller "base" frame used by the DH model. Convert TCP points for display.
_BASE_TO_BASELINK = np.diag([-1.0, -1.0, 1.0])


def show_plan(plan: dict, kin: UR5eKinematics, port: int = 8080, speed: float = 0.5, loop: bool = True) -> None:
    try:
        import viser
        from robot_descriptions.loaders.yourdfpy import load_robot_description
        from viser.extras import ViserUrdf
    except ImportError as e:
        raise RuntimeError("Visualisation needs: pip install viser robot_descriptions yourdfpy") from e

    path = np.asarray(plan["path"], float)
    raw = np.asarray(plan["raw_path"], float)
    dense = densify(path, max_step=speed / 30.0)  # about `speed` rad/s at 30 fps

    server = viser.ViserServer(port=port)
    urdf = load_robot_description("ur5e_description")
    vu = ViserUrdf(server, urdf_or_path=urdf, root_node_name="/ur5e")
    server.scene.add_grid("/floor", width=2.0, height=2.0, cell_size=0.1)

    def tcp_points(p):
        pts = np.array([kin.tcp_position(q) for q in densify(p, 0.02)])
        return pts @ _BASE_TO_BASELINK.T

    server.scene.add_spline_catmull_rom("/tcp_smoothed", points=tcp_points(path), color=(0, 160, 255), thickness=0.006)
    server.scene.add_spline_catmull_rom("/tcp_raw", points=tcp_points(raw), color=(255, 140, 0), thickness=0.003)
    for i, q in enumerate(path):
        server.scene.add_icosphere(f"/waypoints/{i}", radius=0.012, color=(0, 160, 255),
                                   position=tuple(kin.tcp_position(q) @ _BASE_TO_BASELINK.T))

    gui_play = server.gui.add_checkbox("Play", initial_value=True)
    gui_slider = server.gui.add_slider("Frame", min=0, max=len(dense) - 1, step=1, initial_value=0)
    server.gui.add_markdown(f"**{plan['planner']}**  waypoints: {len(path)}  "
                            f"(blue = executed path, orange = raw planner path)")

    print(f"Viser running at http://localhost:{port}  (Ctrl+C to quit)")
    i = 0
    try:
        while True:
            if gui_play.value:
                i = (i + 1) % len(dense) if loop else min(i + 1, len(dense) - 1)
                gui_slider.value = i
            else:
                i = int(gui_slider.value)
            vu.update_cfg(dense[i])
            time.sleep(1.0 / 30.0)
    except KeyboardInterrupt:
        pass
