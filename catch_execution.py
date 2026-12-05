"""Execute one fixed-plane catch using the calibrated gripper TCP."""

from dataclasses import dataclass

import numpy as np


@dataclass
class CatchExecution:
    point: np.ndarray
    rotation: np.ndarray
    arrival: float
    observed_at: float

    def step(self, robot, now, dt, cfg):
        options = cfg["catcher"]
        window = float(options["gripper_close_window_sec"])
        lead = float(options["gripper_close_lead_sec"])
        if now > self.arrival + window:
            return "missed"

        # The SDK tool offset is expressed in the URDF link6 frame.
        offset = np.asarray(cfg["robot"]["grasp_offset_end_m"], dtype=float)
        measured_end = robot.get_end_pose()
        tcp = measured_end[:3, 3] + measured_end[:3, :3] @ offset
        if np.linalg.norm(tcp - self.point) <= float(options["grasp_tolerance_m"]):
            robot.hold_current_position()
            if now >= self.arrival - lead:
                if now - self.observed_at > 0.25:
                    return "stale"
                robot.set_gripper_open(False)
                return "closed"
            return "waiting_ball"

        flange_target = self.point - self.rotation @ offset
        reachable, _ = robot.is_reachable(flange_target)
        if not reachable:
            return "unreachable"
        ok, _ = robot.move_to_cartesian_pos(
            flange_target, fixed_rot=self.rotation,
            max_joint_vel_deg_s=float(cfg["visual_servo"]["max_joint_vel_deg_s"]), dt=dt,
        )
        return "intercepting" if ok else "unreachable"
