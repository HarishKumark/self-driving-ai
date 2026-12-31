SEEDS = {
    "train": range(0, 200),
    "validation": range(1000, 1050),
    "test": range(2000, 2050),
}
RESERVED_FINAL = range(3000, 3100)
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


def scenario_config(split, *, render=False, spawn_lateral=0.0):
    seeds = SEEDS[split]
    config = dict(SIMULATION, start_seed=seeds.start, num_scenarios=len(seeds), use_render=render)
    if spawn_lateral:
        config["vehicle_config"] = dict(SIMULATION["vehicle_config"], spawn_lateral=spawn_lateral)
    return config


def make_env(split, *, idm=False, render=False, spawn_lateral=0.0):
    from metadrive import MetaDriveEnv
    from metadrive.policy.idm_policy import IDMPolicy

    config = scenario_config(split, render=render, spawn_lateral=spawn_lateral)
    if idm:
        config["agent_policy"] = IDMPolicy
    return MetaDriveEnv(config)
