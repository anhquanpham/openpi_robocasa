import numpy as np
import requests
from typing import List
import torch


def preprocess_images(image_tensor, mode="crop"):
    """
    A quick start function to load and preprocess images for model input.
    This assumes the images should have the same shape for easier batching, but our model can also work well with different shapes.

    Args:
        image_tensor (torch.Tensor) : N, C, H, W, float32 tensor with values in [0, 1]
        mode (str, optional): Preprocessing mode, either "crop" or "pad".
                             - "crop" (default): Sets width to 518px and center crops height if needed.
                             - "pad": Preserves all pixels by making the largest dimension 518px
                               and padding the smaller dimension to reach a square shape.

    Returns:
        torch.Tensor: Batched tensor of preprocessed images with shape (N, 3, H, W)

    Raises:
        ValueError: If the input list is empty or if mode is invalid

    Notes:
        - Images with different dimensions will be padded with white (value=1.0)
        - A warning is printed when images have different shapes
        - When mode="crop": The function ensures width=518px while maintaining aspect ratio
          and height is center-cropped if larger than 518px
        - When mode="pad": The function ensures the largest dimension is 518px while maintaining aspect ratio
          and the smaller dimension is padded to reach a square shape (518x518)
        - Dimensions are adjusted to be divisible by 14 for compatibility with model requirements
    """
    # Check for empty list

    # Validate mode
    if mode not in ["crop", "pad"]:
        raise ValueError("Mode must be either 'crop' or 'pad'")

    # Preprocess images

    assert image_tensor.ndim == 4, "Input tensor must have shape (N, 3, H, W)"
    N, C, H, W = image_tensor.shape

    ratio = 518.0 / W
    new_W = 518
    new_H = round(H * (new_W / W) / 14) * 14
    # make new_H divisible by 14

    if mode == "crop":
        # Resize and center crop
        # H_raw = round(new_H / ratio)
        # crop the original image to H_raw
        # if H_raw < H:
        #     top = (H - H_raw) // 2
        #     image_tensor = image_tensor[:, :, top:top+H_raw, :]

        image_tensor = torch.nn.functional.interpolate(
            image_tensor, size=(new_H, new_W), mode="bicubic", align_corners=False
        )
        if new_H > 518:
            top = (new_H - 518) // 2
            image_tensor = image_tensor[:, :, top : top + 518, :]
    else:  # mode == "pad"
        # Resize and pad to square
        image_tensor = torch.nn.functional.interpolate(
            image_tensor, size=(new_H, new_W), mode="bicubic", align_corners=False
        )
        if new_H < 518:
            pad_top = (518 - new_H) // 2
            pad_bottom = 518 - new_H - pad_top
            padding = (0, 0, pad_top, pad_bottom)  # (left, right, top, bottom)
            image_tensor = torch.nn.functional.pad(image_tensor, padding, mode="constant", value=1.0)  # Pad with white

    return image_tensor


class ProgressTracker:
    def __init__(self, base_url, max_horizon=1, img_keys=None, feed_gripper_position=True, always_true_when_exit_freezing_zone=False):
        if img_keys is None:
            img_keys = ["left_image", "wrist_image"]
        self.base_url = base_url
        self.max_horizon = max_horizon
        self.obs_queue = {}
        self.keys = img_keys
        self.feed_gripper_position = feed_gripper_position
        self.subtasks = None
        self.current_subtask = 0
        self.always_true_when_exit_freezing_zone = always_true_when_exit_freezing_zone
        # r = requests.get(f"{self.base_url}/health", timeout=5)
        # print("health:", r.status_code, r.json())

    def set_subtasks(self, prompt: str):
        if self.subtasks is not None:
            return
        ## TODO
        pay_load = {"task_description": prompt}
        r = requests.post(f"{self.base_url}/decompose", json=pay_load, timeout=30)
        print("decompose result:", r.json())
        self.subtasks = r.json()["result"]["subtasks"]

    def process_obs(self, obs, downsample=True):
        """Process observation and convert to JSON-serializable format.

        Each image is expected to be shape (1, 3, H, W) as torch tensor.
        We convert to (H, W, 3) numpy array in uint8 format.
        """
        processed = {}
        for key in self.keys:
            if hasattr(obs, key):
                img_tensor = getattr(obs, key)
                if img_tensor is not None:
                    # Convert from (1, 3, H, W) torch tensor to (H, W, 3) numpy array
                    if downsample:
                        img_tensor = preprocess_images(img_tensor)
                    img_np = img_tensor[0].permute(1, 2, 0).cpu().numpy()
                    # Convert from [0, 1] float to [0, 255] uint8
                    img_uint8 = (img_np * 255).astype(np.uint8)
                    # Convert to list for JSON serialization
                    processed[key] = img_uint8.tolist()
        processed["gripper_position"] = obs.gripper_position.tolist()
        return processed

    def save_obs(self, obs, global_count, downsample=True):
        self.obs_queue[global_count] = self.process_obs(obs, downsample=downsample)
        if len(self.obs_queue) > self.max_horizon:
            ## remove the oldest observation
            self.obs_queue.pop(min(self.obs_queue.keys()))

    def check_completion(self, subtask: str, just_exit_freezing_zone=None):
        """Check if a subtask is completed.
        
        Args:
            subtask: The subtask description to check
            just_exit_freezing_zone: Optional boolean to control VLM calling
                - None: Check completion as normal (always call VLM)
                - True: Check completion (call VLM) - robot just exited freezing zone
                - False: Skip VLM call, return not completed
        
        Returns:
            dict: Result with 'completed' status
        """
        # If just_exit_freezing_zone is False, skip expensive VLM call
        # if just_exit_freezing_zone is False:
        #     print(f"[PROGRESS TRACKER] Skipping VLM check (not just exited freezing zone)")
        #     return {"result": {"completed": False}}
        
        latest_obs = self.obs_queue[max(self.obs_queue.keys())]
        gripper_position = latest_obs["gripper_position"][0][0]
        feed_gripper_position = gripper_position
        if not self.feed_gripper_position:
            feed_gripper_position = None
        payload = {
            "task_description": subtask,
            "gripper_position": feed_gripper_position,
            "trajectory": self.obs_queue,
        }

        if just_exit_freezing_zone is True:
            if self.always_true_when_exit_freezing_zone:
                return {"result": {"completed": True}}
            r = requests.post(f"{self.base_url}/predict", json=payload, timeout=120)
            print("predict result:", r.json())
            print(f'[COMPLETED] {r.json()["result"]["completed"]}')
            return r.json()
        ## NOTE: HACK
        grasping_tasks = ["pick", "grasp"] 
        releasing_tasks = ["put", "pull"]
        if any(e in subtask for e in grasping_tasks) and gripper_position < 0.3:
            print(f"[PROGRESS TRACKER] Skipping grasping subtask: `{subtask}` because gripper position is less than 0.3")
            return {"result": {"completed": False}}
        if any(e in subtask for e in releasing_tasks) and gripper_position > 0.1:
            print(f"[PROGRESS TRACKER] Skipping releasing subtask: `{subtask}` because gripper position is less than 0.1")
            return {"result": {"completed": False}}
        print(f"[PROGRESS TRACKER] Requesting subtask: `{subtask}` | gripper position: {gripper_position}")
        r = requests.post(f"{self.base_url}/predict", json=payload, timeout=120)
        print("predict result:", r.json())
        print(f'[COMPLETED] {r.json()["result"]["completed"]}')
        return r.json()

    def get_subtask(self, just_exit_freezing_zone=None):
        """Get the current subtask and check if it's completed.
        
        Args:
            just_exit_freezing_zone: Optional boolean to control VLM calling
                - None: Check completion as normal (always call VLM)
                - True: Check completion (call VLM) - robot just exited freezing zone
                - False: Skip VLM call, return current subtask without checking
        
        Returns:
            str or None: Current subtask or None if all subtasks completed
        """
        if self.current_subtask >= len(self.subtasks):
            return None
        result = self.check_completion(self.subtasks[self.current_subtask], just_exit_freezing_zone)
        if result["result"]["completed"]:
            self.current_subtask += 1
        if self.current_subtask >= len(self.subtasks):
            return None
        return self.subtasks[self.current_subtask]
