"""CPU PPO checkpoint loading shared by evaluation and the 3D replay."""

from importlib.metadata import version

from stable_baselines3 import PPO
import torch


def dependency_versions():
    return {name: version(name) for name in (
        "stable-baselines3", "torch", "metadrive-simulator", "gymnasium", "numpy", "panda3d",
    )}


class PPOController:
    def __init__(self, checkpoint):
        torch.set_num_threads(1)
        self.model = PPO.load(checkpoint, device="cpu")

    def act(self, vehicle, observation):
        action, _ = self.model.predict(observation, deterministic=True)
        return action
