import gymnasium as gym
import numpy as np

from dance_env import REST, MicrobanDanceEnv


# Arm joint angles in degrees: pitch, outward roll, elbow.
WAIST = (-14, 26, -68)
SHOULDER_HIT = (-45, 54, -102)
SHOULDER_DIP = (-2, 20, -45)
GUARD = (-95, 29, -93)
SIDE_HIT = (-107, 78, 4)
DIAGONAL_HIT = (-146, 44, -4)
LOW_HIT = (-17, 44, 8)

# The opening shoulder accents reference ITZY's WANNABE. The following
# diagonal strikes and knee accents are a solo adaptation for Microban.
# Rows contain half-beats, arms (left and right), head yaw, hip turn, hip roll,
# and knee flexion (left and right). All angles are in degrees.
KEYFRAMES = (
    (2, SHOULDER_DIP, SHOULDER_HIT, 12, 9, -8, 6, 24),
    (1, WAIST, SHOULDER_DIP, -5, -5, 5, 12, 6),
    (1, SHOULDER_HIT, SHOULDER_DIP, -12, -9, 8, 24, 6),
    (1, WAIST, SHOULDER_HIT, 5, 5, -5, 6, 12),
    (1, SHOULDER_HIT, WAIST, -5, -5, 5, 12, 6),
    (2, SHOULDER_DIP, SHOULDER_HIT, 12, 9, -8, 6, 24),
    (2, GUARD, GUARD, 0, 0, 0, 14, 14),
    (2, SIDE_HIT, GUARD, 17, -8, 7, 22, 5),
    (2, GUARD, GUARD, 0, 0, 0, 10, 10),
    (2, GUARD, SIDE_HIT, -17, 8, -7, 5, 22),
    (2, DIAGONAL_HIT, DIAGONAL_HIT, 0, 0, 0, 5, 5),
    (2, LOW_HIT, LOW_HIT, 0, 0, 0, 30, 30),
    (2, DIAGONAL_HIT, SIDE_HIT, 12, -8, 7, 24, 5),
    (2, SIDE_HIT, DIAGONAL_HIT, -12, 8, -7, 5, 24),
    (2, GUARD, GUARD, 0, 0, 0, 20, 20),
    (2, SIDE_HIT, SIDE_HIT, 0, 0, 0, 3, 3),
    (2, DIAGONAL_HIT, LOW_HIT, 14, -5, 5, 16, 5),
    (2, REST, REST, 0, 0, 0, 0, 0),
)


class MicrobanKpopEnv(MicrobanDanceEnv):
    """Fast shoulder accents, arm strikes and weight shifts in a 16-count loop."""

    STEPS_PER_BEAT = 24

    def _keyframes(self):
        indices = {name: index for index, name in enumerate(self.joint_names)}
        poses = [self._home.copy()]
        durations = []
        for half_beats, left, right, head, turn, sway, left_knee, right_knee in KEYFRAMES:
            angles = {"head": head}
            for side, (pitch, roll, elbow), knee, sign in (
                ("left", left, left_knee, 1), ("right", right, right_knee, -1),
            ):
                angles.update({
                    f"{side}_shoulder_pitch": pitch,
                    f"{side}_shoulder_roll": sign * roll,
                    f"{side}_elbow": elbow,
                    f"{side}_hip_yaw": turn,
                    f"{side}_hip_roll": 5 * sign + sway,
                    f"{side}_hip_pitch": -10 - 0.60 * knee,
                    f"{side}_knee": knee,
                    f"{side}_ankle_pitch": -0.40 * knee,
                    f"{side}_ankle_roll": -5 * sign - 0.35 * sway,
                })
            pose = self._home.copy()
            for name, angle in angles.items():
                pose[indices[name]] = np.deg2rad(angle)
            poses.append(pose)
            durations.append(half_beats * self.STEPS_PER_BEAT // 2)
        return np.stack(poses), durations


gym.register(id="MicrobanKpop-v0", entry_point=MicrobanKpopEnv)
