import collections
import dataclasses
import fnmatch
import logging
import math
import pathlib
import imageio
from datetime import datetime
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro
import json
import os
import robocasa.utils.robomimic.robomimic_dataset_utils as FileUtils
import robocasa.utils.robomimic.robomimic_env_utils as EnvUtils
import robocasa.utils.robomimic.robomimic_obs_utils as ObsUtils
import robocasa
from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
from robocasa.utils.dataset_registry_utils import get_task_horizon
import gymnasium as gym
from robocasa.utils.env_utils import convert_action

from robocasa_cam_geometry import camera_K_and_extrinsic_c2w


def _robocasa_arm_joint_position(robot) -> np.ndarray:
    """7-DOF arm joint angles (radians) as a flat vector."""
    qpos = robot.sim.data.qpos
    parts = []
    for addr in robot._ref_arm_joint_pos_indexes:
        if isinstance(addr, slice):
            parts.append(np.asarray(qpos[addr], dtype=np.float32).ravel())
        else:
            parts.append(np.asarray([qpos[int(addr)]], dtype=np.float32))
    return np.concatenate(parts).astype(np.float32)


def _robocasa_gripper_scalar(robot) -> np.ndarray:
    g = robot.get_gripper_joint_positions(robot.arms[0]).astype(np.float32)
    return np.array([float(np.mean(g))], dtype=np.float32)


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    split: str = "pretrain"
    num_trials: int = 50  # Number of rollouts per task
    task_set: list = None
    # Optional env-name filters (applied after expanding TASK_SET_REGISTRY).
    # Supports exact names or glob patterns (via fnmatch), e.g. "NavigateKitchen" or "Navigate*".
    skip_envs: list[str] = dataclasses.field(default_factory=list)

    #################################################################################################################
    # Utils
    #################################################################################################################
    log_dir: str = None

    seed: int = 7  # Random Seed (for reproducibility)


def eval_main(args: Args) -> None:
    # Set random seed
    np.random.seed(args.seed)
    
    split = args.split
    log_dir = args.log_dir
    num_trials = args.num_trials
    resize_size = args.resize_size
    replan_steps = args.replan_steps
    host = args.host
    port = args.port

    all_env_names = []
    for task in args.task_set:
        env_names = TASK_SET_REGISTRY[task]
        all_env_names.extend(env_names)

    if args.skip_envs:
        def _is_skipped(env_name: str) -> bool:
            return any(
                (pattern == env_name) or fnmatch.fnmatch(env_name, pattern)
                for pattern in args.skip_envs
            )

        before = len(all_env_names)
        all_env_names = [n for n in all_env_names if not _is_skipped(n)]
        after = len(all_env_names)
        if after != before:
            logging.info(f"Skipping {before - after} env(s) via --args.skip-envs")

    for env_name in all_env_names:
        # try:
        eval_env(env_name, split, log_dir, num_trials, resize_size, replan_steps, host, port, args.seed)
        # except Exception as e:
        #     print("Exception!")
        #     print(e)

def eval_env(env_name, split, log_dir, num_trials, resize_size, replan_steps, host, port, seed):
    # set args based on task
    assert split in ["pretrain", "target"]
    task_horizon = get_task_horizon(env_name)
    # set dataset path and horizon
    horizon = int(task_horizon * 1.5) # the policy moves slow so give the policy extra time

    now = datetime.now()
    now_formatted = now.strftime("%Y-%m-%d-%H-%M")
    log_path = f"{log_dir}/evals/{split}/{env_name}/{now_formatted}"

    for root, dirs, files in os.walk(os.path.dirname(log_path)):
        if "stats.json" in files:
            print(f"{env_name}/{split}, stats path exists, skipping.")
            return

    pathlib.Path(log_path).mkdir(parents=True, exist_ok=True)


    client = _websocket_client_policy.WebsocketClientPolicy(host, port)

    # Start evaluation
    total_episodes, total_successes = 0, 0
    # Get task
    env = gym.make(f"robocasa/{env_name}", split=split, seed=seed)
    # Start episodes
    task_episodes, task_successes = 0, 0
    for episode_idx in tqdm.tqdm(range(num_trials)):

        # Reset environment
        obs, info = env.reset()
        task_lang = obs["annotation.human.task_description"]
        action_plan = collections.deque()

        # Setup
        t = 0
        replay_images = []

        logging.info(f"Starting episode {task_episodes+1}...")
        while t < horizon:
            # Get preprocessed image
            # IMPORTANT: rotate 180 degrees to match train preprocessing
            img = np.ascontiguousarray(obs["video.robot0_agentview_left"])
            wrist_img = np.ascontiguousarray(obs["video.robot0_eye_in_hand"])
            img = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(img, resize_size, resize_size)
            )
            wrist_img = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(wrist_img, resize_size, resize_size)
            )

            # Save preprocessed image for replay video
            # replay_images.append(img)

            if not action_plan:
                state = np.concatenate(
                    (
                        obs["state.end_effector_position_relative"],
                        obs["state.end_effector_rotation_relative"],
                        obs["state.base_position"],
                        obs["state.base_rotation"],
                        obs["state.gripper_qpos"],
                    ), axis=0
                )
                # state = np.ascontiguousarray(state)
                # Finished executing previous action chunk -- compute new chunk
                # Omniguide guidance keys: left = policy base; right = agentview_right; overhead = dummy (zeros).
                img_right = np.ascontiguousarray(obs["video.robot0_agentview_right"])
                img_right = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(img_right, resize_size, resize_size)
                )
                img_over = np.zeros((resize_size, resize_size, 3), dtype=np.uint8)

                robot = env.env.robots[0]
                sim = env.env.sim
                native_h = env.camera_heights
                native_w = env.camera_widths
                K_l, ext_l = camera_K_and_extrinsic_c2w(
                    sim, "robot0_agentview_left", native_h, native_w, resize_size, resize_size
                )
                K_r, ext_r = camera_K_and_extrinsic_c2w(
                    sim, "robot0_agentview_right", native_h, native_w, resize_size, resize_size
                )
                # No overhead camera: reuse left geometry so matrices stay well-conditioned.
                K_o, ext_o = K_l.copy(), ext_l.copy()

                jp = _robocasa_arm_joint_position(robot)
                gp = _robocasa_gripper_scalar(robot)

                # Prepare observations dict
                element = {
                    "observation/image": img,
                    "observation/wrist_image": wrist_img,
                    "observation/state": state,
                    "prompt": task_lang,
                    # Omniguide guidance keys (policy.py); overhead RGB is dummy zeros.
                    "observation/left_image": img,
                    "observation/left_intrin": K_l,
                    "observation/left_extrin": ext_l,
                    "observation/right_image": img_right,
                    "observation/right_intrin": K_r,
                    "observation/right_extrin": ext_r,
                    "observation/overhead_image": img_over,
                    "observation/overhead_intrin": K_o,
                    "observation/overhead_extrin": ext_o,
                    "observation/joint_position": jp,
                    "observation/gripper_position": gp,
                }

                # Query model to get action
                action_chunk = client.infer(element)["actions"]
                assert (
                    len(action_chunk) >= replan_steps
                ), f"We want to replan every {replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                action_plan.extend(action_chunk[: replan_steps])

            action = action_plan.popleft()
            action = convert_action(action)
            # Execute action in environment
            obs, reward, done, truncated, info = env.step(action)
            done = info["success"] # for robocasa, usuccess entry in info
            replay_img = env.render()
            replay_img = np.ascontiguousarray(replay_img)
            replay_img = image_tools.convert_to_uint8(
                replay_img
            )
            if t % 2 == 0 or t == horizon - 1 or done:
                replay_images.append(replay_img)
            if done:
                task_successes += 1
                total_successes += 1
                break
            t += 1

        task_episodes += 1
        total_episodes += 1

        # Save a replay video of the episode
        suffix = "success" if done else "failure"
        imageio.mimwrite(
            pathlib.Path(log_path) / f"rollout_{episode_idx}_{suffix}.mp4",
            [np.asarray(x) for x in replay_images],
            fps=20,
        )

        # Log current results
        logging.info(f"Success: {done}")
        logging.info(f"# episodes completed so far: {total_episodes}")
        logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

        # Log final results
        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")

    logging.info(f"[{env_name}] Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"[{env_name}] Total episodes: {total_episodes}")
    print()
    with open(os.path.join(log_path, "stats.json"), "w") as f:
        stats = {
            "num_episodes": total_episodes,
            "success_rate": float(total_successes) / float(total_episodes),
        }
        json.dump(stats, f, indent=4)

    # close and delete the env
    env.env.close()
    del env.env
    del env




if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_main)
