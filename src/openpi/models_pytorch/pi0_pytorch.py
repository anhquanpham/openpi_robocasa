import logging
import math

import numpy as np
import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F  # noqa: N812

import sys
import os
sys.path.append(os.getcwd())

import openpi.models.gemma as _gemma
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
import openpi.models_pytorch.preprocessing_pytorch as _preprocessing
def add_point_cloud(*args, **kwargs):
    return None


def add_lines(*args, **kwargs):
    return None


def remove_all(*args, **kwargs):
    """No-op: viser helpers were removed from this fork; OmniGuide used this to clear debug geometry."""
    return None


import openpi.transforms as _transforms
from waypoints.waypoints import get_waypoints_module
from progress_tracker.progress_tracker import ProgressTracker
from typing import Any
from collections import OrderedDict
import torchvision
import time as pytime

def _make_color_steps(num_steps: int) -> np.ndarray:
    n = max(1, int(num_steps))
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return np.stack([255.0 * t, 255.0 * (1.0 - t), 128.0 * np.ones_like(t)], axis=1).astype(int)

def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "cpu":
        # CPU doesn't support bfloat16, use float32 instead
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction

    # Compute the outer product
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def make_att_2d_masks(pad_masks, att_masks):
    """Copied from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: int32[B, N] mask that's 1 where previous tokens cannot depend on
        it and 0 where it shares the same attention mask as the previous token.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


class PI0Pytorch(nn.Module):
    def __init__(
        self, config, guidance_config: dict[str, Any] | None = None, use_b200: bool = False, save_state_dir=None
    ):
        super().__init__()
        self.current_waypoint = None
        self.config = config
        self.pi05 = config.pi05
        self.guidance_config = guidance_config
        self.use_b200 = use_b200
        self.save_state_dir = save_state_dir
        self.viz_viser = guidance_config.viz_viser if guidance_config else True
        os.makedirs("debug/images", exist_ok=True)
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True] if self.pi05 else [False, False],
            precision=config.dtype,
        )

        self.action_in_proj = nn.Linear(32, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, 32)

        if self.pi05:
            self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
            self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)
        else:
            self.state_proj = nn.Linear(32, action_expert_config.width)
            self.action_time_mlp_in = nn.Linear(2 * action_expert_config.width, action_expert_config.width)
            self.action_time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)

        torch.set_float32_matmul_precision("high")
        # self.sample_actions = torch.compile(self.sample_actions, mode="max-autotune")
        self.global_count = 0
        self._fk_correction_ema = None   # exponential moving average of FK offset
        
        # This branch only supports waypoint guidance with 3D waypoints.
        self.guidance_types = set(self.guidance_config.guidance_types)
        waypoints_type = self.guidance_config.extra_config.get("waypoints_type", "2d")
        if self.guidance_types != {"waypoint"}:
            raise NotImplementedError(
                f"This branch only supports guidance_types=['waypoint'], got {sorted(self.guidance_types)}"
            )
        if waypoints_type != "3d":
            raise NotImplementedError(
                f"This branch only supports waypoints_type='3d', got '{waypoints_type}'"
            )
        self.needs_pcd = False
        self.needs_clip = False
        self.waypoints = get_waypoints_module(self.guidance_config)
        # Initialize gradient checkpointing flag
        self.gradient_checkpointing_enabled = False
        self.progress_tracker = ProgressTracker(
            self.guidance_config.extra_config["progress_tracker_url"], max_horizon=1,
            img_keys=self.guidance_config.progress_tracker_img_keys,
            feed_gripper_position=self.guidance_config.feed_gripper_position,
            always_true_when_exit_freezing_zone=self.guidance_config.always_true_when_exit_freezing_zone,
        )

        # Freeze-zone state for waypoint guidance.
        self.semantic_freeze_zone = False
        self.cached_task_relevant_pcd = None
        self.just_exited_freezing_zone = False

        msg = "transformers_replace is not installed correctly. Please install it with `uv pip install transformers==4.53.2` and `cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/`."
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None
        self.post_traj = False

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory optimization."""
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True

        logging.info("Enabled gradient checkpointing for PI0Pytorch model")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False

        logging.info("Disabled gradient checkpointing for PI0Pytorch model")

    def is_gradient_checkpointing_enabled(self):
        """Check if gradient checkpointing is enabled."""
        return self.gradient_checkpointing_enabled

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)


    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38)

    def _preprocess_observation(self, observation, *, train=True):
        """Helper method to preprocess observation."""
        observation = _preprocessing.preprocess_observation_pytorch(observation, train=train)
        return (
            list(observation.images.values()),
            list(observation.image_masks.values()),
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            observation.state,
        )
    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Process images
        for img, img_mask in zip(images, img_masks, strict=True):

            def image_embed_func(img):
                return self.paligemma_with_expert.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)

            bsize, num_img_embs = img_emb.shape[:2]

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))

            # Create attention masks so that image tokens attend to each other
            att_masks += [0] * num_img_embs

        # Process language tokens
        def lang_embed_func(lang_tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # full attention between image and language inputs
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        # Get batch size from the first dimension of the concatenated tensors
        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    def embed_suffix(self, state, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        if not self.pi05:
            if self.state_proj.weight.dtype == torch.float32:
                state = state.to(torch.float32)

            # Embed state
            def state_proj_func(state):
                return self.state_proj(state)

            state_emb = self._apply_checkpoint(state_proj_func, state)

            embs.append(state_emb[:, None, :])
            bsize = state_emb.shape[0]
            device = state_emb.device

            state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
            pad_masks.append(state_mask)

            # Set attention masks so that image and language inputs do not attend to state or actions
            att_masks += [1]

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Fuse timestep + action information using an MLP
        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        if not self.pi05:
            time_emb = time_emb[:, None, :].expand_as(action_emb)
            action_time_emb = torch.cat([action_emb, time_emb], dim=2)

            # Apply MLP layers
            def mlp_func(action_time_emb):
                x = self.action_time_mlp_in(action_time_emb)
                x = F.silu(x)  # swish == silu
                return self.action_time_mlp_out(x)

            action_time_emb = self._apply_checkpoint(mlp_func, action_time_emb)
            adarms_cond = None
        else:
            # time MLP (for adaRMS)
            def time_mlp_func(time_emb):
                x = self.time_mlp_in(time_emb)
                x = F.silu(x)  # swish == silu
                x = self.time_mlp_out(x)
                return F.silu(x)

            time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
            action_time_emb = action_emb
            adarms_cond = time_emb

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.config.action_horizon - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, adarms_cond

    def forward(self, observation, actions, noise=None, time=None) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=True)




        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        # Prepare attention masks
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        # Apply gradient checkpointing if enabled
        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return suffix_out

        suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )

        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)

        # Apply gradient checkpointing to final action projection if enabled
        def action_out_proj_func(suffix_out):
            return self.action_out_proj(suffix_out)

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

        return F.mse_loss(u_t, v_t, reduction="none")

    @torch.no_grad()
    def sample_actions(
        self, device, observation, noise=None, num_steps=10, output_transform=None, prompt=None
    ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        start_total_infer = pytime.time()
        


        # # save_dir = "saved_states/0211/2026_02_11_22:07:28/actions"
        # save_dir = "release_paper_states/0212/2026_02_12_01:31:56/actions"
        # data = torch.load(f"{save_dir}/sample_data_{self.global_count}.pt", weights_only=False)
        # x_t = data["x_t"]
        # self.global_count += 1
        # pytime.sleep(0.75)
        # return x_t

        print("Observation available attributes:")
        print(observation.__dict__.keys())
        print("Prompt:", prompt)
        if self.viz_viser:
            remove_all()
        torchvision.utils.save_image(
            observation.images['base_0_rgb'][0],
            "debug/images/observation_image_0.png",
            normalize=True,
        )
        torchvision.utils.save_image(
            observation.images['left_wrist_0_rgb'][0],
            "debug/images/observation_wrist_0.png",
            normalize=True,
        )

        # Initialize data collection for efficient saving
        save_data = (
            {
                "positions": [],
                "unguided_positions": [],
                "times": [],
                "guided": False,
                "wrist_cam": None,
                "subtask": None,
                "do_guidance": None,
                "dist_to_freeze_zone": None,
                "task_relevant_points": None,
            }
            if self.save_state_dir
            else None
        )
        
        start_ee_extract = pytime.time()
        transform1 = _transforms.AbsoluteActions(_transforms.make_bool_mask(7, -1))  # convert to joint positions
        bsize = observation.state.shape[0]
        raw_action_dict = dict(
            actions=torch.zeros((bsize, 1, 32)).to(observation.state.device), state=observation.state[0]
        )
        out0 = output_transform.transforms[0](raw_action_dict)
        current_ee_position = out0["state"][:3].float().to(device)
        end_ee_extract = pytime.time()
        print(f"[TIME] Initial EE extraction: {end_ee_extract - start_ee_extract:.4f} seconds")

        # ── EE-frame offset compensation ─────────────────────────────────────
        # Modes (set via guidance_config.extra_config["fk_correction_mode"]):
        #
        #   "instant"  – single-step offset: delta = hardware_xyz - fk_xyz.
        #                Fast but noisy (sensitive to joint-velocity / timing lag).
        #
        #   "ema"      – exponential moving average of the offset (default).
        #                Smoother; alpha=0.1 ≈ 10-step time constant.
        #
        #   "relative" – shift waypoints into FK frame instead of correcting pos.
        #                Absolute FK error cancels without touching gradients.
        #
        ee_correction = None          # added to pos in the denoising loop
        ee_correction_hw_xyz = None   # saved for "relative" mode waypoint shift
        ee_current_xyz = None         # saved for "relative" mode

        if observation.cartesian_position is not None:
            fk_correction_mode = self.guidance_config.extra_config.get("fk_correction_mode", "ema")
            fk_ema_alpha = float(self.guidance_config.extra_config.get("fk_ema_alpha", 0.1))

            hardware_xyz = observation.cartesian_position[0, :3].to(device)
            ee_current_xyz = current_ee_position          # (3,) current policy-frame EE position
            instant_offset = hardware_xyz - ee_current_xyz

            if fk_correction_mode == "instant":
                ee_correction = instant_offset

            elif fk_correction_mode == "ema":
                if self._fk_correction_ema is None:
                    self._fk_correction_ema = instant_offset.detach().clone()
                else:
                    self._fk_correction_ema = (
                        fk_ema_alpha * instant_offset.detach()
                        + (1.0 - fk_ema_alpha) * self._fk_correction_ema
                    )
                ee_correction = self._fk_correction_ema

            elif fk_correction_mode == "relative":
                # In relative mode we shift the waypoints (not pos) so no
                # correction tensor is added to pos.  Store the values for use
                # inside the guidance cost block below.
                ee_correction_hw_xyz = hardware_xyz
                # ee_current_xyz already set above

            ema_str = (
                f"  ema_norm={ee_correction.norm().item():.4f}m"
                if ee_correction is not None
                else "  (relative mode – shifting waypoints)"
            )
            print(
                f"[EE_CORRECTION] mode={fk_correction_mode}  "
                f"hardware=[{hardware_xyz[0]:.4f}, {hardware_xyz[1]:.4f}, {hardware_xyz[2]:.4f}]  "
                f"ee=[{ee_current_xyz[0]:.4f}, {ee_current_xyz[1]:.4f}, {ee_current_xyz[2]:.4f}]  "
                f"instant_norm={instant_offset.norm().item():.4f}m"
                + ema_str
            )

        ## Measure subtask progress every control step, as early as possible.
        if "waypoint" in self.guidance_types:
            self.waypoints.update_progress(None, ee_position=current_ee_position, pcd_ret=None, observation=observation)

        wrist_cam = torch.eye(4, device=device, dtype=torch.float32)
        wrist_cam[:3, 3] = current_ee_position
        # if self.viz_viser:
        #     add_frames(
        #         wrist_cam[None],
        #         color=(200, 100, 255),
        #         name="wrist_cam",
        #         radius=0.005,
        #         coord_visible=True,
        #         visible=True,
        #     )

        # Store wrist_cam for later saving
        if save_data is not None:
            save_data["wrist_cam"] = wrist_cam.detach().cpu()

        ## Task progress tracker
        subtask = None
        start_subtask = pytime.time()
        if self.guidance_config.use_subtask_monitor:
            self.progress_tracker.set_subtasks(prompt)
            self.progress_tracker.save_obs(observation, self.global_count, downsample=True)
            
            # Use the flag from the PREVIOUS timestep to decide whether to check completion
            # If not using freeze zone: always check (None)
            # If using freeze zone: only check if we just exited (True), otherwise skip (False)
            if self.guidance_config.use_freeze_zone:
                just_exit_flag = True if self.just_exited_freezing_zone else False
            else:
                just_exit_flag = None  # Always check when not using freeze zone
                
            subtask = self.progress_tracker.get_subtask(
                just_exit_freezing_zone=just_exit_flag)
            # subtask = self.progress_tracker.get_subtask(
            #     just_exit_freezing_zone=None)
            print(f"[SUBTASK MONITOR] Subtask: {subtask} | Just exited freezing zone: {just_exit_flag}")
            
            # Reset the flag after using it
            self.just_exited_freezing_zone = False
            
            if save_data is not None:
                save_data["subtask"] = subtask
        end_subtask = pytime.time()
        print(f"[TIME] Subtask Monitor: {end_subtask - start_subtask:.4f} seconds")

        # Waypoint-only branch: no PCD/CLIP/semantic preprocessing.
        pcd_ret = None
        ## waypoints.update_progress is called earlier every control step

        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)

        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=False)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        dt = -1.0 / num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        # create rainbow colors for num_steps
        colors = _make_color_steps(num_steps)

        x_t = noise.clone()
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        step = 0

        start = pytime.time()
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)  # expanded_time = torch.clamp(time, min=0.05).expand(bsize)
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )

            # Euler step - use new tensor assignment instead of in-place operation

            x_t_0 = x_t + (-time) * v_t
            raw_action_dict = dict(actions=x_t_0[0], state=observation.state[0])
            out0 = output_transform.transforms[0](raw_action_dict)

            out1 = transform1(out0)
            action_t = out1["actions"][:, :12]
            endpos_tip = action_t[:, :3]

            x_t = x_t + dt * v_t
            time += dt

            # if last step, make it visible
            if step == num_steps - 1:
                visible = True

                # if self.viz_viser:
                #     add_frames(
                #         endpos_t,
                #         color=colors[min(step, len(colors) - 1)],
                #         name=f"step_{time.item():.2f}",
                #         radius=0.005,
                #         coord_visible=False,
                #         visible=visible,
                #     )
                if save_data is not None:
                    save_data["unguided_positions"].append(endpos_tip.detach().cpu())
            else:
                visible = False

            step += 1

        end = pytime.time()
        print(f"[TIME] UNGUIDED Denoising : {end - start:.4f} seconds")
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        step = 0
        print("global count:", self.global_count)

        print("[FREEZING ZONE] freezing_zone_threshold:", self.guidance_config.freezing_zone_threshold)
        print("[FREEZING ZONE] exit_freezing_zone_threshold:", self.guidance_config.exit_freezing_zone_threshold)
        
        start_freeze_logic = pytime.time()
        # if "semantic" in self.guidance_types:
        # if True:
        if self.guidance_config.use_freeze_zone:
            all_waypoints = self.waypoints.get_waypoints_3d(pcd_ret=pcd_ret, observation=observation)
            subtask_relevant_points_tensor = all_waypoints[0:1].to(device).float()

            # ## endpos_tip[0:1] is the first action step in the chunk of 15 future actions
            # if self.viz_viser:
            #     print("[VIS] Visualizing unguided prediction for freezing zone check")
            #     # Visualize only the FIRST step of the unguided tip prediction used for freezing zone check
            #     try:
            #         add_point_cloud(
            #             endpos_tip[0:1],
            #             colors=torch.tensor([[1.0, 0.65, 0.0]], device=device).expand(1, 3), # Orange
            #             name="unguided_tip_pred_freeze_check",
            #             point_size=0.005, # Larger point for visibility
            #         )
                    
            #         # Visualize only the FIRST step of the unguided wrist prediction (endpos_t)
            #         add_frames(
            #             endpos_t[0:1],
            #             color=(255, 165, 0), # Orange
            #             name="unguided_wrist_pred_freeze_check",
            #             radius=0.005, # Slightly larger radius
            #             coord_visible=True,
            #             visible=True,
            #         )
            #         add_point_cloud(
            #             subtask_relevant_points_tensor,
            #             colors=torch.tensor([[1.0, 0.0, 0.0]], device=device).expand(subtask_relevant_points_tensor.shape[0], 3), # Red
            #             name="DEBUG_subtask_relevant_points_for_dist",
            #             point_size=0.01,
            #         )
            #     except Exception as e:
            #         print(f"[VIS] Error visualizing unguided prediction for freezing zone check: {e}")


            distances = torch.cdist(endpos_tip[0:1], subtask_relevant_points_tensor)
            ## NOTE: asymmetric distance calculation
            # distances = torch.cdist(init_endpos_tip[0:1], subtask_relevant_points_tensor)
            min_distance_to_target = distances.min().item()
            if save_data is not None:
                # save_data["dist_to_freeze_zone"] = min_distance_to_target
                save_data["task_relevant_points"] = subtask_relevant_points_tensor.detach().cpu()
            # Freezing zone thresholds
            # threshold = 0.1
            if isinstance(self.guidance_config.freezing_zone_threshold, list):
                assert self.guidance_config.use_subtask_monitor, "use_subtask_monitor must be True when freezing_zone_threshold is a list"
                enter_threshold = self.guidance_config.freezing_zone_threshold[self.progress_tracker.current_subtask]
            else:
                enter_threshold = self.guidance_config.freezing_zone_threshold

            # Check if we should enter the freezing zone
            if not self.semantic_freeze_zone and min_distance_to_target < enter_threshold:
                print(f"[SEMANTIC] Entering freezing zone (dist={min_distance_to_target:.4f}m < {enter_threshold}m)")
                self.semantic_freeze_zone = True
                self.cached_task_relevant_pcd = subtask_relevant_points_tensor.clone()
                if save_data is not None:
                    save_data["dist_to_freeze_zone"] = min_distance_to_target
            # Check if we should exit the freezing zone
            elif self.semantic_freeze_zone and self.cached_task_relevant_pcd is not None:
                cached_distances = torch.cdist(endpos_tip[0:1], self.cached_task_relevant_pcd)
                ## NOTE: asymmetric distance calculation
                # cached_distances = torch.cdist(init_endpos_tip[0:1], self.cached_task_relevant_pcd)
                min_cached_distance = cached_distances.min().item()
                if save_data is not None:
                    save_data["dist_to_freeze_zone"] = min_cached_distance

                if isinstance(self.guidance_config.exit_freezing_zone_threshold, list):
                    assert self.guidance_config.use_subtask_monitor, "use_subtask_monitor must be True when freezing_zone_threshold is a list"
                    exit_threshold = self.guidance_config.exit_freezing_zone_threshold[self.progress_tracker.current_subtask]
                else:
                    exit_threshold = self.guidance_config.exit_freezing_zone_threshold

                if min_cached_distance > exit_threshold:
                    print(f"[SEMANTIC] Exiting freezing zone (dist={min_cached_distance:.4f}m > {exit_threshold}m)")
                    self.semantic_freeze_zone = False
                    self.cached_task_relevant_pcd = None
                    self.just_exited_freezing_zone = True  # Set flag when exiting
                else:
                    print(f"[SEMANTIC] Still in freezing zone (dist={min_cached_distance:.4f}m <= {exit_threshold}m)")
            # if self.cached_task_relevant_pcd is not None:
            #     ## add a sphere around the cached task relevant points of radius freezing_zone_threshold
            #     add_point_cloud(
            #         self.cached_task_relevant_pcd,
            #         colors=torch.tensor([[1.0, 0, 1.0]]).expand(self.cached_task_relevant_pcd.shape[0], 3),
            #         name="cached_task_relevant_pcd",
            #         point_size=self.guidance_config.freezing_zone_threshold,
            #     )
            do_guidance = not self.semantic_freeze_zone
            print(
                f"[SEMANTIC] Freeze zone active: {self.semantic_freeze_zone}, min_distance_to_target {min_distance_to_target},should do guidance: {do_guidance}"
            )
        else:
            do_guidance = True
        
        if self.guidance_config.use_subtask_monitor and self.guidance_config.enable_guidance_tasks is not None and self.progress_tracker.current_subtask not in self.guidance_config.enable_guidance_tasks:
            do_guidance=False

        end_freeze_logic = pytime.time()
        print(f"[TIME] Freeze Zone Logic: {end_freeze_logic - start_freeze_logic:.4f} seconds")


        # if "waypoint" in self.guidance_types:
        #     post_traj = input("Post trajectory? (y/n): ")
        #     if post_traj.lower() != "y":
        #         post_traj = False
        #     else:
        #         post_traj = True
        #     do_guidance = True
        # else:
        #     do_guidance = input("Do guidance? (y/n): ")
        #     if do_guidance.lower() != "y":
        #         do_guidance = False
        #     else:
        #         do_guidance = True

        # do_guidance = True ## NOTE: TMP: for debugging
        # post_traj = True  # Set to True for full trajectory matching, False for sequential waypoint following
        init_guidance_steps = self.guidance_config.init_steps
        init_colors = _make_color_steps(init_guidance_steps + 1)
        start_guided = pytime.time()
        if do_guidance:
            if self.guidance_types != {"waypoint"}:
                raise NotImplementedError("Only waypoint guidance is supported on this branch.")
            
            x_t = noise.clone()

            # colors for optional visualization hooks
            colors = _make_color_steps(num_steps)
            wrist_colors = _make_color_steps(num_steps)
            best_cost = -float("inf")
            best_x_t = x_t.clone()
            while time >= -dt / 2:
                expanded_time = time.expand(bsize)  # expanded_time = torch.clamp(time, min=0.05).expand(bsize)

                if self.guidance_config.stop_grad:
                    v_t = self.denoise_step(
                        state,
                        prefix_pad_masks,
                        past_key_values,
                        x_t,
                        expanded_time,
                    )
                    x_t.requires_grad_()  ## NOTE: buggy but legacy and faster

                # Euler step - use new tensor assignment instead of in-place operation
                with torch.enable_grad():
                    if not self.guidance_config.stop_grad:
                        x_t.requires_grad_() ## NOTE: "correct" DPS
                        v_t = self.denoise_step(
                            state,
                            prefix_pad_masks,
                            past_key_values,
                            x_t,
                            expanded_time,
                        )
                    x_t_0 = x_t + (-time) * v_t
                    raw_action_dict = dict(actions=x_t_0[0], state=observation.state[0])
                    out0 = output_transform.transforms[0](raw_action_dict)
                    # out1 = output_transform.transforms[1](out0)
                    out1 = transform1(out0)
                    action_t = out1["actions"][:, :12]
                    pos = action_t[:, :3]  # N x 3 in RoboCasa EE action space

                    # Apply EE correction: either shift pos (instant/ema) so it lives in
                    # world frame, or leave pos untouched and shift waypoints later (relative).
                    if ee_correction is not None:
                        pos = pos + ee_correction  # broadcast over 15 steps

                    pos.retain_grad()

                    # Initialize prev_grad to track cumulative gradients for visualization
                    prev_grad = None
                    total_cost = 0.0

                    if "waypoint" in self.guidance_types:
                        if self.guidance_config.extra_config.get("waypoints_type", "2d") != "3d":
                            assert pcd_ret is not None, "Point cloud required for waypoint guidance"
                        # Always use sequential_match for 3D waypoints with subtask decomposition.
                        # Fall back to progress tracker for other waypoint types.
                        if hasattr(self.waypoints, "current_subtask_idx"):
                            self.post_traj = True
                        else:
                            self.post_traj = self.progress_tracker.current_subtask >= 1
                        print(
                            f"[WAYPOINT] Post trajectory: {self.post_traj} | "
                            f"waypoint_subtask={getattr(self.waypoints, 'current_subtask_idx', 'N/A')} | "
                            f"tracker_subtask={self.progress_tracker.current_subtask}"
                        )
                        if self.waypoints.is_active(pcd_ret=pcd_ret, observation=observation):
                            
                            ## NOTE: kinda a hack
                            if self.post_traj:
                                
                                matched_pts = self.waypoints.sequential_match(pos)

                                # Relative-mode: pull waypoints into EE frame so the cost is
                                # computed in a frame consistent with the unshifted pos tensor.
                                # Equivalent to: matched_pts_fk = matched_pts - instant_offset
                                #              = matched_pts - (hardware - ee_current)
                                if ee_correction_hw_xyz is not None and ee_current_xyz is not None:
                                    relative_offset = ee_correction_hw_xyz - ee_current_xyz
                                    matched_pts = matched_pts - relative_offset

                                all_waypoints = self.waypoints.get_waypoints_3d(pcd_ret=pcd_ret, observation=observation)
                                add_point_cloud(
                                    all_waypoints,
                                    colors=torch.tensor([[1.0, 0, 1.0]]).expand(all_waypoints.shape[0], 3),
                                    name="all_waypoints",
                                    point_size=0.01,
                                )
                                add_lines(
                                    pos[: matched_pts.shape[0]],
                                    matched_pts,
                                    colors=torch.tensor((0, 1.0, 0)),
                                    name=f"matched_lines_{time.item():.2f}",
                                    line_width=1.0,
                                )

                                cost = -5.0 * (pos[: matched_pts.shape[0]] - matched_pts).pow(2).sum()  # squared distance
                            else:
                                current_waypoint = self.waypoints.get_current_waypoint(
                                    pcd_ret=pcd_ret, observation=observation
                                )

                                if len(current_waypoint.shape) == 1:
                                    current_waypoint = current_waypoint.unsqueeze(0)
                                add_point_cloud(
                                    current_waypoint,
                                    colors=torch.tensor([[0, 1.0, 1.0]]),
                                    name="current_waypoint",
                                    point_size=0.05,
                                )
                                cost = (
                                    -(pos[: self.guidance_config.num_guided] - current_waypoint).pow(2).sum()
                                )  # squared distance, num_guided = 8 for drawer
                                dist = torch.norm(pos[0] - current_waypoint, p=2)
                                if dist < 0.1:
                                    cost *= 0.0

                            # distance = torch.norm(pos - current_waypoint, p=2, dim=-1)  # (15,)
                            # cost = -(torch.log(distance + 0.01)).sum()  # log(d) -> gradient = 1/d

                            print(f"waypoint cost: {cost.item():.4f}")
                            # cost = cost.mean()
                            # cost *= 0.4
                            total_cost += cost.item()
                            cost.backward(retain_graph=True)

                            # Visualize waypoint-specific gradient
                            waypoint_grad = pos.grad.clone() if prev_grad is None else pos.grad.clone() - prev_grad
                            # add_lines(
                            #     pos,
                            #     pos + waypoint_grad * 0.02,
                            #     colors=torch.tensor((0, 1.0, 0)),
                            #     name=f"waypoint_grad_{time.item():.2f}",
                            #     line_width=2.0,
                            # )
                            prev_grad = pos.grad.clone()

                        else:
                            # Waypoint not active, no guidance
                            cost = torch.tensor(0.0, device=device, requires_grad=True)
                            cost.backward(retain_graph=True)
                        

                    # Visualize total gradient (combined effect of all guidance types)
                    guidance_vec = pos.grad  # if step < num_steps - 5 else torch.zeros_like(pos).to(pos.device)
                    # import pdb; pdb.set_trace()
                    if guidance_vec is None:
                        guidance_vec = torch.zeros_like(pos).to(pos.device)

                    if self.viz_viser:
                        add_lines(
                            pos,
                            pos + guidance_vec * 0.04,
                             colors=torch.tensor((1.0, 1, 0)),
                            #  colors=torch.tensor((1.0, 1, 1.0)),
                            # colors=torch.tensor((1.0, 0.0, 0.0)), # Bright Red for better visibility
                            name=f"total_grad_{time.item():.2f}",
                            line_width=4.0,
                        )
                        add_point_cloud(pos, colors=colors[min(step, len(colors) - 1)], name=f"pos_{time.item():.2f}", point_size=0.01)

                    # Collect data instead of saving immediately
                    if save_data is not None:
                        save_data["positions"].append(pos.detach().cpu())
                        save_data["times"].append(time.item())
                        save_data["guided"] = True
                        save_data["do_guidance"] = do_guidance

                    grad_raw = x_t.grad  # if step < num_steps - 5 else torch.zeros_like(x_t).to(x_t.device)
                    if grad_raw is None:
                        grad_raw = torch.zeros_like(x_t).to(x_t.device)

                    guide = grad_raw

                epsilon = 1.0
                rho = (1.0-epsilon/4.0)/(1.0+epsilon/4.0)
                if init_guidance_steps > 0:
                    if init_guidance_steps == self.guidance_config.init_steps:
                        start_best_of_n = pytime.time()
                    # if self.viz_viser:
                    #     add_point_cloud(pos, colors=init_colors[init_guidance_steps], name=f"init_{init_guidance_steps}")

                    # z = self.sample_noise(actions_shape, device)
                    # max_guide_length = 1.0
                    # guide_length = guide.norm(p=2, dim=-1, keepdim=True)
                    # guide_length = torch.clamp(guide_length, max=max_guide_length)
                    # guide = guide / (guide.norm(p=2, dim=-1, keepdim=True) + 1e-8) * guide_length
                    # x_t = rho * x_t + (1.0-rho**2)**0.5 * (z + epsilon**0.5/2.0 * guide)
                    # # x_t += guide
                    # init_guidance_steps -= 1
                    print(f"init_step: {init_guidance_steps}, total_cost: {total_cost:.4f}, best_cost: {best_cost:.4f}")
                    if total_cost > best_cost:
                        best_cost = total_cost
                        best_x_t = x_t.clone()
                    x_t = self.sample_noise(actions_shape, device)
                    init_guidance_steps -= 1
                    if init_guidance_steps == 0:
                        end_best_of_n = pytime.time()
                        print(f"[TIME] Best-of-N Iteration: {end_best_of_n - start_best_of_n:.4f} seconds")
                        print(f"[GUIDANCE] Completed initial {self.guidance_config.init_steps} unguided steps, best cost achieved: {best_cost:.4f}")
                        x_t = best_x_t.clone()
                        init_guidance_steps -= 1  # to avoid entering this block again
                    continue  # skip guidance for initial steps
                guide_length = guide.norm(p=2, dim=-1, keepdim=True)
                max_guide_length = self.guidance_config.max_guide_length
                guide_length = torch.clamp(guide_length, max=max_guide_length)
                guide = guide / (guide.norm(p=2, dim=-1, keepdim=True) + 1e-8) * guide_length

                x_t = x_t + dt * v_t + self.guidance_config.guidance_factor * guide# * (1.0-(time+dt))
                # x_t = x_t + dt * v_t +  guide
                time += dt

                # if last step, make it visible
                # if step == num_steps - 1:
                #     visible = True
                #     all_trans[-1][:, :3, 3] = pos
                #     if self.viz_viser:
                #         add_frames(
                #             all_trans[-1],
                #             color=colors[min(step, len(colors) - 1)],
                #             name=f"guided_step_{time.item():.2f}",
                #             radius=0.005,
                #             coord_visible=False,
                #             visible=visible,
                #         )
                # else:
                #     visible = False

                step += 1

        self.global_count += 1
        end = pytime.time()
        print(f"[TIME] GUIDED Denoising : {end - start_guided:.4f} seconds")
        
        end_total_infer = pytime.time()
        print(f"[TIME] Total Sample Actions: {end_total_infer - start_total_infer:.4f} seconds")

        # Save all collected data at once
        # if save_data is not None:
        #     start = pytime.time()
        #     if len(save_data["positions"]) > 0:
        #         save_data["positions"] = torch.stack(save_data["positions"])
        #         save_data["unguided_positions"] = torch.stack(save_data["unguided_positions"])
        #         save_data["times"] = torch.tensor(save_data["times"])
        #     save_data["global_count"] = self.global_count - 1  # Save the count before increment
        #     # save_data["x_t"] = x_t.detach().cpu()
        #     # save_data["x_t"] = x_t
        #     # save_data["pcd_ret"] = pcd_ret
        #     # save_data["observation"] = observation
        #     torch.save(save_data, f"{self.save_state_dir}/actions/sample_data_{self.global_count - 1}.pt")
        #     print(f"[SAVE] Saved sample data to {self.save_state_dir}/actions/sample_data_{self.global_count - 1}.pt")
        #     end = pytime.time()
        #     print(f"[TIME] save infer data: {end - start:.4f} seconds")
        # add breakpoint
        # import pdb; pdb.set_trace()
        return x_t

    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)
