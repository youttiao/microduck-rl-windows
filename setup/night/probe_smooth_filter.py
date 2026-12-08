"""验证「平滑滤波权重」到底有没有生效。

管线里 (soma_retargeting_pipeline.py):
    smooth_joint_filter_coord_masks, ... = newton_utils.create_joint_coord_masks(
        self.ik_model, smooth_joint_filter_objective_body_masks, 0.0)
    if int(np.count_nonzero(self.smooth_joint_filter_coord_masks)) == 0:
        self.smooth_joint_filter_weight = 0.0

也就是说: 配置里没有 'smooth_joint_filter_objective_body_masks' 时,
权重会被强制置 0 —— Web 面板上的「平滑滤波权重」滑块对 MicroDuck 是无效的。

用法:
    uv run python -I D:/duck/setup/probe_smooth_filter.py [动作名]
"""
import json
import pathlib
import sys

import numpy as np
import warp as wp

REPO = pathlib.Path(r"D:\duck\repos\soma-retargeter")
sys.path.insert(0, str(REPO))

import newton  # noqa: F401,E402
import soma_retargeter.io.bvh as bvh_utils  # noqa: E402
import soma_retargeter.pipelines.utils as pu  # noqa: E402
from soma_retargeter.io.utils import load_json  # noqa: E402
from soma_retargeter.pipelines.soma_retargeting_pipeline import (  # noqa: E402
    SomaRetargetingPipeline,
)
from soma_retargeter.robotics.robot_registry import (  # noqa: E402
    register_robots_path, registry,
)
from soma_retargeter.utils.space_conversion_utils import (  # noqa: E402
    FacingDirectionType, SpaceConverter,
)

ROBOT = "microduck"


def main() -> int:
    motion = sys.argv[1] if len(sys.argv) > 1 else "Neutral_walk_forward_002__A057"
    wp.init()
    register_robots_path(str(REPO / "assets/robotics"))

    entry = registry.get(ROBOT)
    root = pathlib.Path(entry.manifest_dir)
    base_cfg = load_json(root / entry.retarget_configs["soma"])

    skel, anim = bvh_utils.load_bvh(str(REPO / "assets/motions/bvh" / f"{motion}.bvh"))
    conv = SpaceConverter(FacingDirectionType.MUJOCO)
    bvh_tx = conv.transform(wp.transform_identity())

    def run(masks, weight, label):
        cfg = json.loads(json.dumps(base_cfg))
        if masks is not None:
            cfg["smooth_joint_filter_objective_body_masks"] = masks
        cfg["smooth_joint_filter_weight"] = weight
        p = SomaRetargetingPipeline(skel, "soma", ROBOT, retarget_config=cfg)
        p.clear()
        p.add_input_motions([anim], [bvh_tx], True)
        buf = p.execute()[0]
        data = np.array([buf.get_data(i) for i in range(buf.num_frames)])
        J = np.rad2deg(data[:, 7:])
        D = np.abs(np.diff(J, axis=0))
        print(f"  {label:38s} effective_weight={p.smooth_joint_filter_weight:6.1f}  "
              f"max_jump={D.max():7.2f} deg  frames>30deg={(D.max(axis=1) > 30).sum():4d}")

    print("=== smooth filter effectiveness ===")
    run(None, 0.0, "no mask, weight 0")
    run(None, 20.0, "no mask, weight 20 (forced to 0)")
    run({"leg": [1, 1, 1], "leg_2": [1, 1, 1]}, 20.0, "mask=knee, weight 20")
    run({"leg": [1, 1, 1], "leg_2": [1, 1, 1]}, 60.0, "mask=knee, weight 60")
    run({"leg": [1, 1, 1], "leg_2": [1, 1, 1],
         "upper_leg_left": [1, 1, 1], "upper_leg_right": [1, 1, 1]}, 60.0,
        "mask=knee+hipPitch, weight 60")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
