from collections.abc import Sequence
import logging
import os
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


def _convert_observation_image_uint8_numpy_to_float_minus_one_one(data: dict) -> None:
    """Match ``Observation.from_dict`` for numpy uint8 before PyTorch tensorization.

    ``Policy.infer`` converts arrays to torch before ``Observation.from_dict`` runs; that skips the
    numpy-only uint8 branch in ``from_dict`` and leaves ``images`` as torch.uint8, which fails
    jaxtyping. Converting here preserves the legacy [-1, 1] float pipeline.
    """
    if "image" not in data or not isinstance(data["image"], dict):
        return
    for key in list(data["image"].keys()):
        arr = data["image"][key]
        if isinstance(arr, np.ndarray) and arr.dtype == np.uint8:
            data["image"][key] = arr.astype(np.float32) / 255.0 * 2.0 - 1.0


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
        save_state_dir: str | None = None,
        guidance_config: dict[str, Any] | None = None,
    ):
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        self._save_state_dir = save_state_dir
        self._guidance_config = guidance_config
        if self._save_state_dir is not None:
            os.makedirs(self._save_state_dir, exist_ok=True)

        if self._is_pytorch_model:
            self._model = self._model.to(self._pytorch_device)
            self._model.eval()
            self._sample_actions = self._model.sample_actions
        else:
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

        self._model.save_state_dir = self._save_state_dir

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)

        if self._is_pytorch_model:
            # Attach extra fields used by the OmniGuide waypoint/tether path.
            if "observation/left_image" in obs:
                inputs["left_image"] = obs["observation/left_image"].astype(np.float32) / 255.0
            elif "observation/image" in obs:
                inputs["left_image"] = obs["observation/image"].astype(np.float32) / 255.0
            if "observation/right_image" in obs:
                inputs["right_image"] = obs["observation/right_image"].astype(np.float32) / 255.0
            elif "observation/wrist_image" in obs:
                inputs["right_image"] = obs["observation/wrist_image"].astype(np.float32) / 255.0
            if "observation/overhead_image" in obs:
                inputs["overhead_image"] = obs["observation/overhead_image"].astype(np.float32) / 255.0
            if "observation/wrist_image" in obs:
                inputs["wrist_image"] = obs["observation/wrist_image"].astype(np.float32) / 255.0
            if "observation/left_intrin" in obs:
                inputs["left_intrin"] = obs["observation/left_intrin"]
            if "observation/right_intrin" in obs:
                inputs["right_intrin"] = obs["observation/right_intrin"]
            if "observation/overhead_intrin" in obs:
                inputs["overhead_intrin"] = obs["observation/overhead_intrin"]
            if "observation/left_extrin" in obs:
                inputs["left_extrin"] = obs["observation/left_extrin"]
            if "observation/right_extrin" in obs:
                inputs["right_extrin"] = obs["observation/right_extrin"]
            if "observation/overhead_extrin" in obs:
                inputs["overhead_extrin"] = obs["observation/overhead_extrin"]
            if "observation/left_depth" in obs:
                inputs["left_depth"] = obs["observation/left_depth"]
            if "observation/right_depth" in obs:
                inputs["right_depth"] = obs["observation/right_depth"]
            if "observation/overhead_depth" in obs:
                inputs["overhead_depth"] = obs["observation/overhead_depth"]
            if "observation/joint_position" in obs:
                inputs["joint_position"] = obs["observation/joint_position"]
            if "observation/gripper_position" in obs:
                inputs["gripper_position"] = obs["observation/gripper_position"]
            if "observation/cartesian_position" in obs:
                inputs["cartesian_position"] = obs["observation/cartesian_position"]
            if "observation/cube" in obs:
                inputs["cube"] = obs["observation/cube"]

        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            _convert_observation_image_uint8_numpy_to_float_minus_one_one(inputs)
            def _to_torch(x):
                if isinstance(x, np.ndarray):
                    return torch.from_numpy(x).to(self._pytorch_device)[None, ...]
                if np.isscalar(x):
                    return torch.as_tensor(x, device=self._pytorch_device)[None, ...]
                return x

            inputs = jax.tree.map(_to_torch, inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        start_time = time.monotonic()
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)
            if noise.ndim == 2:
                noise = noise[None, ...]
            sample_kwargs["noise"] = noise
        if self._is_pytorch_model:
            sample_kwargs["output_transform"] = self._output_transform
            if "prompt" in obs:
                sample_kwargs["prompt"] = obs["prompt"]

        observation = _model.Observation.from_dict(inputs)

        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(
                sample_rng_or_pytorch_device,
                observation,
                **sample_kwargs,
            ),
        }
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        model_time = time.monotonic() - start_time

        outputs = self._output_transform(outputs)
        # Mirror OmniGuide serving behavior for waypoint guidance:
        # - Optionally force-close gripper after post-trajectory mode
        # - Override gripper with waypoint module's per-subtask command
        if getattr(self._guidance_config, "always_close_post_traj", False) and getattr(self._model, "post_traj", False):
            outputs["actions"][:, 7] = 1.0
        waypoints_obj = getattr(self._model, "waypoints", None)
        gripper_cmd = getattr(waypoints_obj, "get_gripper_command", lambda: None)()
        if gripper_cmd is not None:
            outputs["actions"][:, 7] = float(gripper_cmd)
            gripper_str = "CLOSED" if gripper_cmd >= 0.5 else "OPEN"
            print(
                f"[GRIPPER] subtask_idx={waypoints_obj.current_subtask_idx}  "
                f"override -> {gripper_str} ({float(gripper_cmd):.1f})  "
                f"(all {outputs['actions'].shape[0]} action steps set)"
            )
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
