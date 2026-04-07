import dataclasses
import datetime
import json
import os
from dataclasses import dataclass
from typing import Any

import hydra
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

from openpi.policies import policy_config as _policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config as _config
from typing import Union, List


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


@dataclass
class GuidanceConfig:
    guidance_types: list[str] = dataclasses.field(default_factory=lambda: ["collision"])  ## choices: ["collision", "semantic", "waypoint", "vlm_pointer", "tactile", "none"]
    guidance_factor: float = 0.05
    use_subtask_monitor: bool = False
    init_steps: int = 0
    extra_config: dict[str, Any] = dataclasses.field(default_factory=dict)
    enable_sam2_segmenter: bool = False
    max_guide_length: float = 1.0
    clip_percentile: float = 95
    min_similarity_threshold: float = None
    clip_kernel: int = 1
    freezing_zone_threshold: Union[float, List[float]] = 0.1
    gripper_threshold: float = 0.3
    use_freeze_zone: bool = True
    target_vlm_subtask: int = None
    exit_freezing_zone_threshold: Union[float, List[float]] = None
    num_guided: int = 10
    stop_grad: bool = False
    viz_viser: bool = True
    # progress_tracker_img_keys: List[str] = ["left_image", "wrist_image"]
    progress_tracker_img_keys: List[str] = None
    feed_gripper_position: bool = True
    always_true_when_exit_freezing_zone: bool = False
    always_close_post_traj: bool = False
    clip_feature_type: str = "plain"
    enable_guidance_tasks: list[int] = None
    subtask_clip_percentile: int = 90
    subtask_min_similarity_threshold: float = None
    subtask_clip_kernel: int = 11
    target_collision_subtask: int = None

@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg: DictConfig) -> None:
    # Print config for debugging
    print("Configuration:")
    print(OmegaConf.to_yaml(cfg))

    # This branch serves the Robocasa pi0.5 checkpoint with PyTorch guidance.
    training_config = _config.get_config("pi05_robocasa_pretrain_human300")
    print("\nPolicy Mode: ROBOCASA PI0.5 (PyTorch guidance path)")

    # Determine checkpoint directory
    checkpoint_dir = cfg.checkpoint_dir_b200 if cfg.use_b200 else cfg.checkpoint_dir_local

    # Setup save state directory with organized subfolders
    save_state_dir = None
    if cfg.save_states_base_dir:
        date = datetime.datetime.now(tz=datetime.UTC).strftime("%m%d")
        timestamp = datetime.datetime.now(tz=datetime.UTC).strftime("%Y_%m_%d_%H:%M:%S")
        save_state_dir = f"{cfg.save_states_base_dir}/{date}/{timestamp}"

        # Create organized subdirectories
        os.makedirs(save_state_dir, exist_ok=True)
        os.makedirs(f"{save_state_dir}/observations", exist_ok=True)
        os.makedirs(f"{save_state_dir}/actions", exist_ok=True)
        os.makedirs(f"{save_state_dir}/visualizations", exist_ok=True)

    print("Using checkpoint dir:", checkpoint_dir)

    # Convert guidance config from OmegaConf to GuidanceConfig dataclass
    guidance_types_raw = OmegaConf.to_container(cfg.guidance_config.guidance_types, resolve=True)
    if isinstance(guidance_types_raw, list):
        guidance_types = guidance_types_raw
    else:
        guidance_types = [guidance_types_raw]
    
    guidance_config = GuidanceConfig(
        guidance_types=guidance_types,
        guidance_factor=float(cfg.guidance_config.guidance_factor),
        use_subtask_monitor=bool(cfg.guidance_config.use_subtask_monitor),
        init_steps=int(cfg.guidance_config.init_steps),
        extra_config=OmegaConf.to_container(cfg.guidance_config.extra_config, resolve=True),
        clip_percentile=int(cfg.guidance_config.clip_percentile),
        clip_kernel=int(cfg.guidance_config.clip_kernel),
        max_guide_length=float(cfg.guidance_config.max_guide_length),
        enable_sam2_segmenter=bool(cfg.guidance_config.enable_sam2_segmenter),
        freezing_zone_threshold=cfg.guidance_config.freezing_zone_threshold,
        gripper_threshold=float(cfg.gripper_threshold),
        min_similarity_threshold=None if cfg.guidance_config.min_similarity_threshold is None else float(cfg.guidance_config.min_similarity_threshold),
        use_freeze_zone=bool(cfg.guidance_config.use_freeze_zone),
        target_vlm_subtask=cfg.guidance_config.target_vlm_subtask,
        exit_freezing_zone_threshold=cfg.guidance_config.exit_freezing_zone_threshold,
        num_guided=int(cfg.guidance_config.num_guided),
        stop_grad=bool(cfg.guidance_config.stop_grad),
        viz_viser=bool(cfg.viz_viser),
        progress_tracker_img_keys=OmegaConf.to_container(cfg.guidance_config.progress_tracker_img_keys, resolve=True) if cfg.guidance_config.progress_tracker_img_keys is not None else None,
        feed_gripper_position=bool(cfg.guidance_config.feed_gripper_position),
        always_true_when_exit_freezing_zone=bool(cfg.guidance_config.always_true_when_exit_freezing_zone),
        always_close_post_traj=bool(cfg.guidance_config.always_close_post_traj),
        clip_feature_type=cfg.guidance_config.clip_feature_type,
        enable_guidance_tasks=OmegaConf.to_container(cfg.guidance_config.enable_guidance_tasks, resolve=True) if cfg.guidance_config.enable_guidance_tasks is not None else None,
        subtask_clip_percentile=int(cfg.guidance_config.subtask_clip_percentile),
        subtask_min_similarity_threshold=None if cfg.guidance_config.subtask_min_similarity_threshold is None else float(cfg.guidance_config.subtask_min_similarity_threshold),
        subtask_clip_kernel=int(cfg.guidance_config.subtask_clip_kernel),
        target_collision_subtask=cfg.guidance_config.target_collision_subtask,
        )

    # Save the guidance config for future reference (at root level)
    if save_state_dir:
        save_json(dataclasses.asdict(guidance_config), f"{save_state_dir}/guidance_config.json")

    # Create policy
    policy = _policy_config.create_trained_policy(
        training_config,
        checkpoint_dir,
        save_state_dir=save_state_dir,
        guidance_config=guidance_config,
        use_b200=cfg.use_b200,
    )

    # Start server
    server = WebsocketPolicyServer(policy=policy, host="0.0.0.0", port=cfg.port)
    server.serve_forever()


if __name__ == "__main__":
    # Clear any existing Hydra instance (helpful for development/reloading)
    GlobalHydra.instance().clear()
    main()
