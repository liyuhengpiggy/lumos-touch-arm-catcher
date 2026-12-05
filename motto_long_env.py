import gymnasium as gym
import numpy as np

from mocap_env import MOTION, MicrobanMocapEnv, sample_motion, torso_frame, unit


# Three sections of the same Music Bank performance, in source order.
CLIPS = (("01", 3), ("02", 3), ("03", 2))
TRANSITION_SECONDS = 1.0


def align(previous, following):
    prev_pelvis, prev_torso = previous[:2]
    pelvis, torso, feet, feet_rotation, upper, lower, head = following
    previous_forward = prev_torso[-1, :2, 0]
    next_forward = torso[0, :2, 0]
    yaw = np.arctan2(previous_forward[1], previous_forward[0]) - np.arctan2(next_forward[1], next_forward[0])
    cos, sin = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    pelvis = pelvis @ rotation.T
    shift = np.r_[prev_pelvis[-1, :2] - pelvis[0, :2], 0.0]
    return (pelvis + shift, rotation @ torso, feet @ rotation.T + shift,
            rotation @ feet_rotation, upper @ rotation.T, lower @ rotation.T, head)


def bridge(previous, following, steps):
    """Link takes at their endpoints, moving the feet in succession."""
    phase = np.arange(1, steps) / steps
    blend = 0.5 * (1 - np.cos(np.pi * phase))
    start = [part[-1] for part in previous]
    end = [part[0] for part in following]

    def interpolate(index):
        weight = blend.reshape(-1, *([1] * start[index].ndim))
        return (1 - weight) * start[index] + weight * end[index]

    torso = interpolate(1)
    torso = torso_frame(torso[..., 1], torso[..., 2])
    feet = np.empty((len(phase), 2, 3))
    for side, window in enumerate(((0.05, 0.48), (0.52, 0.95))):
        progress = np.clip((phase - window[0]) / (window[1] - window[0]), 0, 1)
        weight = 0.5 * (1 - np.cos(np.pi * progress))[:, None]
        feet[:, side] = (1 - weight) * start[2][side] + weight * end[2][side]
        horizontal = np.linalg.norm(end[2][side, :2] - start[2][side, :2])
        height = np.clip(0.35 * horizontal, 0, 0.022)
        feet[:, side, 2] += height * np.sin(np.pi * progress) ** 2
    feet_rotation = interpolate(3)
    feet_rotation = torso_frame(feet_rotation[..., 1], feet_rotation[..., 2])
    return interpolate(0), torso, feet, feet_rotation, unit(interpolate(4)), unit(interpolate(5)), interpolate(6)


class MicrobanMottoLongEnv(MicrobanMocapEnv):
    """A longer non-looping routine assembled from three recorded Motto sections."""

    def _source_motion(self):
        parts = []
        transition_steps = round(TRANSITION_SECONDS / self.dt)
        for clip, track in CLIPS:
            motion = sample_motion(self.dt, MOTION.with_name(f"itzy-motto-{clip}.npz"), track)
            if parts:
                motion = align(parts[-1], motion)
                parts.append(bridge(parts[-1], motion, transition_steps))
            parts.append(motion)
        return tuple(np.concatenate(components, axis=0) for components in zip(*parts, strict=True))


gym.register(id="MicrobanMottoLong-v0", entry_point=MicrobanMottoLongEnv)
