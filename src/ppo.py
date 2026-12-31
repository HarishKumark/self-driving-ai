"""CPU PPO checkpoint loading shared by evaluation and the 3D replay."""

from importlib.metadata import version

from stable_baselines3 import PPO
import torch

from src.controller import LaneController


def dependency_versions():
    return {name: version(name) for name in (
        "stable-baselines3", "torch", "metadrive-simulator", "gymnasium", "numpy", "panda3d",
    )}


def mask_previous_controls(observation):
    masked = observation.copy()
    masked[..., 5:7] = 0.5
    return masked


def lane_assisted_action(action, observation):
    # MetaDrive encodes rightward offset and rightward heading above 0.5.
    # Positive steering turns left. Leave the policy's pedal command intact.
    corrected = action.copy()
    offset = observation[..., 8] - 0.5
    heading = observation[..., 2] - 0.5
    corrected[..., 0] = (action[..., 0] + 0.8 * offset + 2.4 * heading).clip(-1, 1)
    return corrected


class PPOController:
    lane_assist = False
    speed_assist = None

    def __init__(self, checkpoint, *, lane_assist=False, speed_assist=False):
        self.speed_assist = LaneController() if speed_assist else None
        self.lane_assist = lane_assist
        torch.set_num_threads(1)
        self.model = PPO.load(checkpoint, device="cpu")
        self.masks_previous_controls = getattr(self.model, "masks_previous_controls", False)

    def act(self, vehicle, observation):
        if self.masks_previous_controls:
            observation = mask_previous_controls(observation)
        action, _ = self.model.predict(observation, deterministic=True)
        if self.lane_assist:
            action = lane_assisted_action(action, observation)
        if self.speed_assist:
            action = action.copy()
            action[1] = self.speed_assist.limit_pedal(action[1], vehicle.speed, observation)
        return action
