SEEDS = {
    "train": range(0, 200),
    "validation": range(1000, 1010),
    "test": range(2000, 2050),
}
LIDAR_RAYS = 240
LIDAR_RANGE = 50
SIMULATION = {
    "map": 3,
    "traffic_density": 0.10,
    "traffic_mode": "trigger",
    "random_traffic": False,
    "random_spawn_lane_index": True,
    "accident_prob": 0.0,
    "store_map": False,
    "horizon": 1000,
    "physics_world_step_size": 0.02,
    "decision_repeat": 5,
    "manual_control": False,
    "discrete_action": False,
    "driving_reward": 1.0,
    "speed_reward": 0.1,
    "use_lateral_reward": False,
    "success_reward": 10.0,
    "out_of_road_penalty": 5.0,
    "crash_vehicle_penalty": 5.0,
    "crash_object_penalty": 5.0,
    "crash_sidewalk_penalty": 0.0,
    "vehicle_config": {"lidar": {"num_lasers": LIDAR_RAYS, "distance": LIDAR_RANGE}},
}


def scenario_config(split, *, render=False):
    seeds = SEEDS[split]
    return dict(SIMULATION, start_seed=seeds.start, num_scenarios=len(seeds), use_render=render)


def make_env(split, *, idm=False, render=False):
    from metadrive import MetaDriveEnv
    from metadrive.policy.idm_policy import IDMPolicy

    config = scenario_config(split, render=render)
    if idm:
        config["agent_policy"] = IDMPolicy
    return MetaDriveEnv(config)
