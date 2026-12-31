from dataclasses import dataclass
from math import atan2, hypot, pi, radians, sin

import numpy as np

from src.scenarios import LIDAR_RANGE, LIDAR_RAYS


@dataclass(frozen=True)
class ControllerSettings:
    cruise_mps: float = 12.0
    corner_mps: float = 7.0
    steering_gain: float = 1.6
    speed_gain: float = 0.42
    following_seconds: float = 1.7
    standstill_gap_m: float = 4.0
    lidar_half_angle_deg: float = 12.0


class LaneController:
    """Track the simulator's route geometry and use lidar for forward clearance."""

    def __init__(self, settings=ControllerSettings()):
        self.settings = settings
        angles = np.arange(-LIDAR_RAYS // 2, LIDAR_RAYS // 2) * (2 * pi / LIDAR_RAYS)
        self.forward_rays = np.flatnonzero(np.abs(angles) <= radians(settings.lidar_half_angle_deg))
        offsets = angles[self.forward_rays]
        self.forward_rays = (self.forward_rays - LIDAR_RAYS // 2) % LIDAR_RAYS
        self.forward_projection = np.cos(offsets)
        self.side_projection = np.sin(offsets)

    def act(self, vehicle, observation):
        settings = self.settings
        navigation = vehicle.navigation
        lanes = navigation.current_ref_lanes
        lane = vehicle.lane if vehicle.lane in lanes else min(
            lanes, key=lambda candidate: abs(candidate.local_coordinates(vehicle.position)[1])
        )
        distance, _ = lane.local_coordinates(vehicle.position)
        lookahead = 5.0 + 0.5 * vehicle.speed
        target_distance = distance + lookahead
        target_lane = lane
        if target_distance > lane.length and navigation.next_ref_lanes:
            next_lanes = navigation.next_ref_lanes
            lane_end = lane.position(lane.length, 0)
            target_lane = min(next_lanes, key=lambda candidate: hypot(*(candidate.position(0, 0) - lane_end)))
            target_distance -= lane.length
        x, y = target_lane.position(min(target_lane.length, target_distance), 0) - vehicle.position
        error = (atan2(y, x) - vehicle.heading_theta + pi) % (2 * pi) - pi
        steering = settings.steering_gain * sin(error)

        gap = self.forward_gap(observation)
        following_speed = max(0.0, (gap - settings.standstill_gap_m) / settings.following_seconds)
        corner_speed = max(settings.corner_mps, settings.cruise_mps * (1.0 - 1.8 * abs(error)))
        throttle = settings.speed_gain * (min(following_speed, corner_speed) - vehicle.speed)
        return np.asarray(np.clip([steering, throttle], -1.0, 1.0), dtype=np.float32)

    def forward_gap(self, observation):
        ranges = observation[-LIDAR_RAYS:][self.forward_rays] * LIDAR_RANGE
        in_lane = (ranges < LIDAR_RANGE) & (np.abs(ranges * self.side_projection) <= 1.6)
        return min(ranges[in_lane] * self.forward_projection[in_lane], default=LIDAR_RANGE)

    def limit_pedal(self, pedal, speed, observation):
        """Simulation heuristic using distance from ego centre, in metres."""
        gap = self.forward_gap(observation)
        if gap >= LIDAR_RANGE:
            return pedal
        settings = self.settings
        # Allow for vehicle nose, one decision interval and braking at 6 m/s?.
        if gap <= 3.0 + 0.1 * speed + speed ** 2 / 12:
            return -1.0
        target = max(0.0, (gap - settings.standstill_gap_m) / settings.following_seconds)
        return max(-1.0, min(pedal, settings.speed_gain * (target - speed)))
