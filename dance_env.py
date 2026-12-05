import gymnasium as gym
import numpy as np

from microban_env import MicrobanEnv


# Joint angles in degrees. Shoulder roll is outward on either side.
# Upper-body adaptation of Stretching and Chest Expansion from Radio Calisthenics No. 9.
REST = (10, 10, -20)
FORWARD = (-97, 8, -8)
SWEEP = (-32, 54, -12)
DIAGONAL_UP = (-154, 43, 4)
CHEST = (-103, 45, -105)
OPEN = (-111, 70, -5)

# One eight-count phrase per exercise. Both feet support the smaller weight shifts.
# Each row has left arm, right arm, head yaw, and left/right knee flexion.
BEATS = (
    (FORWARD, FORWARD, 0, 0, 0),
    (SWEEP, SWEEP, 8, 10, 3),
    (DIAGONAL_UP, DIAGONAL_UP, 0, 4, 2),
    (REST, REST, 0, 0, 0),
    (FORWARD, FORWARD, 0, 0, 0),
    (SWEEP, SWEEP, -8, 3, 10),
    (DIAGONAL_UP, DIAGONAL_UP, 0, 2, 4),
    (REST, REST, 0, 0, 0),
    (CHEST, CHEST, 0, 3, 3),
    (OPEN, OPEN, 0, 0, 0),
    (CHEST, OPEN, -20, 12, 4),
    (REST, REST, 0, 0, 0),
    (CHEST, CHEST, 0, 3, 3),
    (OPEN, OPEN, 0, 0, 0),
    (OPEN, CHEST, 20, 4, 12),
    (REST, REST, 0, 0, 0),
)


class MicrobanDanceEnv(MicrobanEnv):
    """Learn joint tracking and balance while performing a cyclic dance reference."""

    STEPS_PER_BEAT = 32

    def __init__(self, render_mode=None, disturbances=False):
        super().__init__(target_speed=0, render_mode=render_mode)
        self.disturbances = disturbances
        self._arm_mask = np.array(["shoulder" in name or "elbow" in name for name in self.joint_names])
        self._residual_scale = np.where(self._arm_mask, 0.30, 0.16)
        self._trajectory = self._build_trajectory()
        self.episode_steps = 2 * len(self._trajectory)
        self._pushes = np.zeros((self.episode_steps, 2))

        size = self.observation_space.shape[0] + 4 + self.model.nu
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)

    def _build_trajectory(self):
        poses, durations = self._keyframes()
        if np.any(poses < self._joint_low) or np.any(poses > self._joint_high):
            raise ValueError("The choreography contains a pose outside the Microban joint limits")

        intervals = []
        for start, end, steps in zip(poses[:-1], poses[1:], durations, strict=True):
            fraction = np.arange(steps) / steps
            blend = (0.5 - 0.5 * np.cos(np.pi * fraction))[:, None]
            intervals.append(start + blend * (end - start))
        return np.concatenate(intervals)

    def _keyframes(self):
        indices = {name: index for index, name in enumerate(self.joint_names)}
        keyframes = [self._home.copy()]
        for left, right, head, left_knee, right_knee in BEATS:
            angles = {}
            for side, (pitch, roll, elbow), knee, sign in (
                ("left", left, left_knee, 1), ("right", right, right_knee, -1),
            ):
                angles.update({
                    f"{side}_shoulder_pitch": pitch,
                    f"{side}_shoulder_roll": sign * roll,
                    f"{side}_elbow": elbow,
                    f"{side}_hip_pitch": -10 - 0.45 * knee,
                    f"{side}_knee": knee,
                    f"{side}_ankle_pitch": -0.55 * knee,
                })
            pose = self._home.copy()
            for name, angle in {**angles, "head": head}.items():
                pose[indices[name]] = np.deg2rad(angle)
            keyframes.append(pose)
        return np.stack(keyframes), [self.STEPS_PER_BEAT] * len(BEATS)

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        if self.disturbances:
            self._pushes.fill(0)
            for fraction in (0.125, 0.375, 0.625, 0.875):
                step = int(fraction * self.episode_steps)
                start = step + self.np_random.integers(-32, 33)
                angle = self.np_random.uniform(0, 2 * np.pi)
                magnitude = self.np_random.uniform(0.35, 0.9)
                self._pushes[start:start + 4] = magnitude * np.array([np.cos(angle), np.sin(angle)])
        return observation, info

    def _reference(self, step):
        return self._trajectory[step % len(self._trajectory)]

    def _joint_targets(self, action):
        return self._reference(self._steps + 1) + self._residual_scale * action

    def _balance_error(self, position, xy_velocity):
        return np.linalg.norm(position[:2]), np.linalg.norm(xy_velocity)

    def _orientation_reward(self, rotation):
        return 0.4 * rotation[2, 2] + 0.2 * rotation[0, 0]

    def _reward(self, action, position, xy_velocity, rotation, fallen):
        error = self.data.qpos[self._position_ids] - self._reference(self._steps)
        arm_error = np.mean(np.square(error[self._arm_mask]))
        body_error = np.mean(np.square(error[~self._arm_mask]))
        drift, speed = self._balance_error(position, xy_velocity)
        action_change = np.mean(np.square(action - self._last_action))
        return (
            2.0 * np.exp(-6.0 * arm_error) + 0.55 * np.exp(-12.0 * body_error)
            + self._orientation_reward(rotation)
            - 3.0 * drift - 0.30 * speed - 0.10 * action_change
            - 0.04 * np.mean(np.square(action)) - 2.0 * float(fallen)
        )

    def _observation(self):
        step = self._steps + 1
        phase = 2 * np.pi * (step % len(self._trajectory)) / len(self._trajectory)
        error = self._reference(step) - self.data.qpos[self._position_ids]
        return np.concatenate(
            (super()._observation(), [np.sin(phase), np.cos(phase)],
             self.data.qpos[self._root_position][:2], error), dtype=np.float32,
        )

    def step(self, action):
        if self.disturbances:
            self.data.xfrc_applied[self._trunk_id, :2] = self._pushes[self._steps]
        observation, reward, fallen, truncated, info = super().step(action)
        error = self._reference(self._steps) - self.data.qpos[self._position_ids]
        info["arm_error_deg"] = float(np.rad2deg(np.mean(np.abs(error[self._arm_mask]))))
        return observation, reward, fallen, truncated, info


gym.register(id="MicrobanDance-v0", entry_point=MicrobanDanceEnv)
