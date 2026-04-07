from collections.abc import Sequence
import dataclasses
import logging
import os
import pathlib
from typing import Any

import torch

import openpi.models.model as _model
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms
import openpi.shared.normalize as _normalize
from omegaconf import OmegaConf


@dataclasses.dataclass
class PolicyConfig:
    model: _model.BaseModel
    norm_stats: dict[str, transforms.NormStats]

    input_layers: Sequence[transforms.DataTransformFn]
    output_layers: Sequence[transforms.DataTransformFn]

    model_type: _model.ModelType = _model.ModelType.PI0
    default_prompt: str | None = None
    sample_kwargs: dict[str, Any] | None = None


@dataclasses.dataclass
class GuidanceConfig:
    guidance_types: list[str] = dataclasses.field(default_factory=lambda: ["waypoint"])
    guidance_factor: float = 0.05
    use_subtask_monitor: bool = False
    init_steps: int = 0
    extra_config: dict[str, Any] = dataclasses.field(default_factory=dict)
    enable_sam2_segmenter: bool = False
    max_guide_length: float = 1.0
    clip_percentile: float = 95
    min_similarity_threshold: float | None = None
    clip_kernel: int = 1
    freezing_zone_threshold: float | list[float] = 0.1
    gripper_threshold: float = 0.3
    use_freeze_zone: bool = True
    target_vlm_subtask: int | None = None
    exit_freezing_zone_threshold: float | list[float] | None = None
    num_guided: int = 10
    stop_grad: bool = False
    viz_viser: bool = True
    progress_tracker_img_keys: list[str] | None = None
    feed_gripper_position: bool = True
    always_true_when_exit_freezing_zone: bool = False
    always_close_post_traj: bool = False
    clip_feature_type: str = "plain"
    enable_guidance_tasks: list[int] | None = None
    subtask_clip_percentile: int = 90
    subtask_min_similarity_threshold: float | None = None
    subtask_clip_kernel: int = 11
    target_collision_subtask: int | None = None


def _load_default_upper_drawer_guidance_config() -> GuidanceConfig:
    """Load default waypoint guidance profile used by this branch."""
    def _resolve(value):
        return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value

    cfg_path = pathlib.Path(__file__).resolve().parents[3] / "config" / "guidance" / "upper_drawer.yaml"
    cfg = OmegaConf.load(cfg_path)
    guidance_types_raw = _resolve(cfg.guidance_types)
    guidance_types = guidance_types_raw if isinstance(guidance_types_raw, list) else [guidance_types_raw]
    return GuidanceConfig(
        guidance_types=guidance_types,
        guidance_factor=float(cfg.guidance_factor),
        use_subtask_monitor=bool(cfg.use_subtask_monitor),
        init_steps=int(cfg.init_steps),
        extra_config=_resolve(cfg.extra_config),
        enable_sam2_segmenter=bool(cfg.enable_sam2_segmenter),
        max_guide_length=float(cfg.max_guide_length),
        clip_percentile=float(cfg.clip_percentile),
        min_similarity_threshold=(
            None if cfg.min_similarity_threshold is None else float(cfg.min_similarity_threshold)
        ),
        clip_kernel=int(cfg.clip_kernel),
        freezing_zone_threshold=_resolve(cfg.freezing_zone_threshold),
        use_freeze_zone=bool(cfg.use_freeze_zone),
        target_vlm_subtask=cfg.target_vlm_subtask,
        exit_freezing_zone_threshold=_resolve(cfg.exit_freezing_zone_threshold),
        num_guided=int(cfg.num_guided),
        stop_grad=bool(cfg.stop_grad),
        progress_tracker_img_keys=(
            _resolve(cfg.progress_tracker_img_keys)
            if cfg.progress_tracker_img_keys is not None
            else None
        ),
        feed_gripper_position=bool(cfg.feed_gripper_position),
        always_true_when_exit_freezing_zone=bool(cfg.always_true_when_exit_freezing_zone),
        always_close_post_traj=bool(cfg.always_close_post_traj),
        clip_feature_type=str(cfg.clip_feature_type),
        enable_guidance_tasks=(
            _resolve(cfg.enable_guidance_tasks)
            if cfg.enable_guidance_tasks is not None
            else None
        ),
        subtask_clip_percentile=int(cfg.subtask_clip_percentile),
        subtask_min_similarity_threshold=(
            None if cfg.subtask_min_similarity_threshold is None else float(cfg.subtask_min_similarity_threshold)
        ),
        subtask_clip_kernel=int(cfg.subtask_clip_kernel),
        target_collision_subtask=cfg.target_collision_subtask,
    )


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
    save_state_dir: str | None = None,
    guidance_config: dict[str, Any] | None = None,
    use_b200: bool = False,
) -> _policy.Policy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: The kwargs to pass to the `sample_actions` method. If not provided, the default
            kwargs will be used.
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
    """
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))

    # This branch only supports PyTorch guidance checkpoints.
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)
    if not is_pytorch:
        raise ValueError(
            f"Expected PyTorch checkpoint at {weight_path}. "
            "Please convert the checkpoint to model.safetensors first."
        )
    if guidance_config is None:
        guidance_config = _load_default_upper_drawer_guidance_config()
        logging.info("No guidance_config provided; using default config/guidance/upper_drawer.yaml")

    logging.info("Loading model...")
    model = train_config.model.load_pytorch(
        train_config,
        weight_path,
        guidance_config=guidance_config,
        use_b200=use_b200,
    )
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")

    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        
        # Soroush: change this code to load norm stats from files instead
        if data_config.asset_id is None:
            # norm stats are assumed to be located in checkpoint assets folder
            norm_stats = _normalize.load(checkpoint_dir / "assets")
            logging.info(f"Loaded norm stats from {str(checkpoint_dir / 'assets')}")
            # data_dirs = data_config.data_dirs
            # if len(data_dirs) == 1:
            #     d = data_dirs[0]
            #     norm_stats = _groot_openpi_dataset._load_norm_stats_from_groot_dataset(d)
            #     logging.info(f"Loaded norm stats from local data dir: {d}")
            # else:
            #     norm_stats = _groot_openpi_dataset._load_norm_stats_from_groot_mixture_dataset(data_dirs)
            #     logging.info(f"Loaded combined norm stats from {len(data_dirs)} data dirs")
        else:
            norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    # Determine the device for PyTorch runtime if needed.
    if is_pytorch and pytorch_device is None:
        pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        is_pytorch=True,
        pytorch_device=pytorch_device if is_pytorch else "cpu",
        save_state_dir=save_state_dir,
        guidance_config=guidance_config,
    )
