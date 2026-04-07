import torch
import numpy as np


class Waypoints:
    def __init__(self, threshold_distance=0.01, num_guided=2):
        self.way_point_progress = 0  ## which waypoint we are following
        self.threshold_distance = threshold_distance  ## distance threshold to consider we have reached the waypoint
        self.num_guided = num_guided  ## number of waypoints to guide towards

    def get_waypoints_3d(self, kwargs: dict) -> torch.Tensor:
        pass  ## subclass should implement this

    def is_active(self, **kwargs) -> bool:
        return self.way_point_progress < len(self.get_waypoints_3d(**kwargs))

    def update_progress(self, ee, **kwargs):
        waypoints_3d = self.get_waypoints_3d(**kwargs)
        self.current_waypoint = waypoints_3d[self.way_point_progress]
        if self.is_close(ee, self.current_waypoint):
            self.way_point_progress += 1
        return self.way_point_progress

    def get_current_waypoint(self, **kwargs):
        return self.get_waypoints_3d(**kwargs)[self.way_point_progress]

    def get_waypoint_progress_cost(self, pos, **kwargs):
        """
        pos: (N, 3)
        """
        current_waypoint = self.get_current_waypoint(**kwargs)
        return ((pos[: self.num_guided] - current_waypoint) ** 2).sum()

    def is_close(self, ee, current_waypoint):
        ## ee.shape: (B, 4, 4) where B=1 for batch size 1, 4x4 is the pose
        ## (translation, rotation) of the end-effector in the world frame
        ## ee_position.shape: (3,), just location (translation) of the end-effector in the world frame
        ee_position = ee[0, :3, 3]  # or with tip offset: (ee @ self.tip_coord)[0, :3]
        ## ee_position.shape: (3,), just location (translation) of the end-effector in the world frame
        waypoint_progress_cost = ((ee_position - current_waypoint) ** 2).sum()
        return waypoint_progress_cost < self.threshold_distance


class TimWaypointsFrom3D(Waypoints):
    def __init__(self, waypoints_3d_path, threshold_distance=0.01, num_guided=2, camera_view="right", tether_url=None,
                 min_subtask_steps=3):
        # self.traj_cam = torch.from_numpy(np.load(waypoints_3d_path)).to("cuda")
        traj = torch.from_numpy(np.load(waypoints_3d_path).astype("float32")).to("cuda")
        self.traj_cam = traj[:, :3]                              # (N, 3) XYZ only for guidance
        self.traj_gripper = traj[:, 6] if traj.shape[1] > 6 else None  # (N,) gripper col, if present
        self.camera_view = camera_view
        if tether_url is not None:
            from tether.tether_client import TetherClient
            self.tether = TetherClient(tether_url)
        else:
            self.tether = None
        self._tether_step = 0
        self.current_subtask_idx = 0
        self._control_step = 0
        # threshold_distance: metres, either a single float or a list of floats (one per
        # subtask).  A list entry of null falls back to the first element (or the scalar).
        # Stored as squared values internally for the dist_sq comparisons.
        if isinstance(threshold_distance, (list, tuple)):
            default = threshold_distance[0]
            self._subtask_thresholds_sq = [
                (v if v is not None else default) ** 2 for v in threshold_distance
            ]
            base_threshold_sq = default ** 2
        else:
            self._subtask_thresholds_sq = None  # use scalar path
            base_threshold_sq = threshold_distance ** 2
        self._threshold_distance_scalar_sq = base_threshold_sq
        # min_subtask_steps: robot must spend at least this many steps in a subtask
        # before it is eligible to advance, preventing instant skips on trajectory load.
        self.min_subtask_steps = min_subtask_steps
        self._steps_in_subtask = 0
        self._decompose_subtasks()
        super().__init__(base_threshold_sq, num_guided)

    def _threshold_sq_for(self, subtask_idx: int) -> float:
        """Return the squared distance threshold for the given subtask index."""
        if self._subtask_thresholds_sq is None:
            return self._threshold_distance_scalar_sq
        if subtask_idx < len(self._subtask_thresholds_sq):
            return self._subtask_thresholds_sq[subtask_idx]
        return self._subtask_thresholds_sq[-1]  # clamp to last entry

    def _decompose_subtasks(self):
        """Split trajectory into subtasks wherever the gripper state changes.

        Builds self.subtask_slices: a list of (start, end) index pairs into
        self.traj_cam / self.waypoint_3d, one entry per contiguous gripper-state
        segment.  E.g. gripper=[0,0,1,1,0] → [(0,2),(2,4),(4,5)].
        """
        if self.traj_gripper is None:
            self.subtask_slices = [(0, len(self.traj_cam))]
            return
        gripper = self.traj_gripper
        slices = []
        start = 0
        for i in range(1, len(gripper)):
            if (gripper[i].item() >= 0.5) != (gripper[i - 1].item() >= 0.5):
                slices.append((start, i))
                start = i
        slices.append((start, len(gripper)))
        self.subtask_slices = slices
        gripper_vals = [gripper[s].item() for s, _ in slices]
        print(f"[SUBTASKS] {len(slices)} subtasks decomposed from gripper signal: {list(zip(slices, gripper_vals))}")

    def compute_waypoint_in_world(self, observation):
        if self.camera_view == "right":
            R = observation.right_extrin[0, :3, :3]
            t = observation.right_extrin[0, :3, 3]
        elif self.camera_view == "left":
            R = observation.left_extrin[0, :3, :3]
            t = observation.left_extrin[0, :3, 3]
        elif self.camera_view == "overhead":
            R = observation.overhead_extrin[0, :3, :3]
            t = observation.overhead_extrin[0, :3, 3]
        elif self.camera_view == "world":
            self.waypoint_3d = self.traj_cam  # N x 3
            return
        else:
            raise ValueError(f"Invalid camera view: {self.camera_view}")
        self.waypoint_3d = (R @ self.traj_cam.T).T + t.unsqueeze(0)  # N x 3

    def get_waypoints_3d(self, observation, **kwargs) -> torch.Tensor:
        ## convert to world frame
        if self.tether is not None:
            if self._tether_step % 2000000000000 == 0:
                changed, new_waypoints = self.tether.check_trajectory(observation)
                if changed:
                    self.traj_cam = new_waypoints[:, :3]
                    if new_waypoints.shape[1] > 6:
                        self.traj_gripper = new_waypoints[:, 6]
                    self.current_subtask_idx = 0
                    self._steps_in_subtask = 0
                    self._control_step = 0
                    self._decompose_subtasks()
            self._tether_step += 1
        self.way_point_progress = 0  ## reset progress every time we get waypoints
        self.compute_waypoint_in_world(observation)
        waypoints_local = self.waypoint_3d.clone()  # tensor
        return waypoints_local
        ## HACK: Tim hack, always follow the first waypoint which is the contact point
        ## bc the trajectory is cut in half, and this is the latter half, times a large number to always have this guidance
        ## being active!

    # def get_gripper_command(self, ee_pos, gripper_open_proximity_threshold=0.05):
    #     """Return gripper command using the same waypoint index the guidance is targeting.

    #     Convention: gripper=0.0 → fully open, gripper=1.0 → fully closed.

    #     Always returns the continuous value — every step follows the trajectory gripper.
    #     Returns None if trajectory has no gripper column.
    #     """
    #     if self.traj_gripper is None:
    #         return None
    #     idx = min(self.way_point_progress, len(self.traj_gripper) - 1)
    #     cmd = self.traj_gripper[idx].item()
    #     state_str = "CLOSED" if cmd >= 0.5 else "OPEN"
    #     print(f"[GRIPPER] guidance waypoint idx={idx}, gripper_val={cmd:.3f} → {state_str}")
    #     return cmd

    def is_active(self, **kwargs) -> bool:
        ## HACK: for tim, always set to True!
        ## because this attraction point is always ON!
        return True

    def update_progress(self, ee, **kwargs):
        """Advance to the next subtask when the ee reaches the last waypoint of the current subtask.

        Two guards prevent premature advancement:
          1. dist_sq < threshold_distance  (threshold_distance is stored squared internally)
          2. _steps_in_subtask >= min_subtask_steps  (minimum dwell time)
        """
        self._control_step += 1
        self.compute_waypoint_in_world(kwargs["observation"])
        sub_start, sub_end = self.subtask_slices[self.current_subtask_idx]
        last_waypoint = self.waypoint_3d[sub_end - 1]

        # RoboCasa policy is already in end-effector action/state space.
        # We use the caller-provided ee_position directly and avoid FK fallback.
        ee_position = kwargs.get("ee_position")
        if ee_position is None:
            raise ValueError("update_progress requires ee_position for RoboCasa EE-space guidance.")
        print(
            f"[EE] step={self._control_step}  source=EE_ACTION(predicted/current)  "
            f"xyz=[{ee_position[0]:.4f}, {ee_position[1]:.4f}, {ee_position[2]:.4f}]"
        )
        dist_sq = ((ee_position - last_waypoint) ** 2).sum().item()
        dist = dist_sq ** 0.5
        current_threshold_sq = self._threshold_sq_for(self.current_subtask_idx)
        threshold_dist = current_threshold_sq ** 0.5  # back to metres for display
        gripper_val = self.traj_gripper[sub_start].item() if self.traj_gripper is not None else float("nan")
        gripper_str = "CLOSED" if gripper_val >= 0.5 else "OPEN"

        self._steps_in_subtask += 1

        # Dedicated distance line — one per control step, easy to grep with [DIST]
        print(
            f"[DIST] step={self._control_step}  subtask={self.current_subtask_idx}  "
            f"dist_to_subtask_end={dist:.4f}m  threshold={threshold_dist:.4f}m"
        )
        print(
            f"[SUBTASK] idx={self.current_subtask_idx}/{len(self.subtask_slices) - 1}  "
            f"slice=[{sub_start}:{sub_end}]  gripper={gripper_str}({gripper_val:.0f})  "
            f"dist_to_end={dist:.4f}m  threshold={threshold_dist:.4f}m  "
            f"steps={self._steps_in_subtask}/{self.min_subtask_steps}"
        )

        close_enough = dist_sq < current_threshold_sq
        dwelled_enough = self._steps_in_subtask >= self.min_subtask_steps

        if close_enough and dwelled_enough:
            if self.current_subtask_idx < len(self.subtask_slices) - 1:
                prev_idx = self.current_subtask_idx
                self.current_subtask_idx += 1
                self._steps_in_subtask = 0
                new_start, new_end = self.subtask_slices[self.current_subtask_idx]
                new_gripper = self.traj_gripper[new_start].item() if self.traj_gripper is not None else float("nan")
                new_gripper_str = "CLOSED" if new_gripper >= 0.5 else "OPEN"
                print(
                    f"[SUBTASK] *** Reached threshold (dist={dist:.4f}m) after {self.min_subtask_steps} steps — "
                    f"advanced {prev_idx} → {self.current_subtask_idx}  "
                    f"new slice=[{new_start}:{new_end}]  new gripper={new_gripper_str}({new_gripper:.0f}) ***"
                )
        elif close_enough and not dwelled_enough:
            print(
                f"[SUBTASK] Within threshold (dist={dist:.4f}m) but waiting for dwell "
                f"({self._steps_in_subtask}/{self.min_subtask_steps} steps)"
            )
        return self.current_subtask_idx

    def get_gripper_command(self) -> float | None:
        """Return the binary gripper command (0.0 or 1.0) for the current subtask.

        Reads the gripper value from the first frame of the current subtask and
        snaps it to 0 or 1.  Returns None if the trajectory has no gripper column.
        """
        if self.traj_gripper is None:
            return None
        sub_start, _ = self.subtask_slices[self.current_subtask_idx]
        raw = self.traj_gripper[sub_start].item()
        cmd = 1.0 if raw >= 0.5 else 0.0
        return cmd

    def sequential_match(self, pos):
        """
        pos: (N, 3)
        Match each pos to the closest waypoint in sequence, searching only within
        the current subtask's waypoints.  When all waypoints in the current
        subtask are exhausted the subtask index advances to the next one so
        that subsequent calls search the next gripper-state segment.
        """
        sub_start, sub_end = self.subtask_slices[self.current_subtask_idx]
        current_waypoints = self.waypoint_3d[sub_start:sub_end]

        first_waypoint = 0
        matched_waypoints = []
        matched_indices = []  # trajectory indices (absolute, into full waypoint_3d)
        matched_dists = []
        for i in range(pos.shape[0]):
            min_dist = float("inf")
            min_idx = first_waypoint
            for j in range(first_waypoint, len(current_waypoints)):
                dist = torch.norm(pos[i] - current_waypoints[j])
                if dist < min_dist:
                    min_dist = dist
                    min_idx = j
            matched_waypoints.append(current_waypoints[min_idx])
            matched_indices.append(sub_start + min_idx)
            matched_dists.append(min_dist.item())
            first_waypoint = min_idx + 1
            if first_waypoint >= len(current_waypoints):
                break

        pairs = ", ".join(
            f"pos[{i}]→traj[{matched_indices[i]}](dist={matched_dists[i]:.3f}m)"
            for i in range(len(matched_indices))
        )
        print(
            f"[MATCH] step={self._control_step}  subtask={self.current_subtask_idx}  "
            f"slice=[{sub_start}:{sub_end}]  matched={len(matched_indices)}pts  |  {pairs}"
        )

        return torch.stack(matched_waypoints, dim=0)


class WaypointsFrom2D(Waypoints):
    def __init__(self, waypoints_2d_path, camera_view="left", threshold_distance=0.01, num_guided=2):
        self.waypoints_2d = torch.load(waypoints_2d_path)  ## (num_waypoints, 2)
        self.camera_view = camera_view
        self.img_order = {"left": 0, "right": 1, "overhead": 2}
        super().__init__(threshold_distance, num_guided)

    def get_waypoints_3d(self, pcd_ret: dict, **kwargs) -> torch.Tensor:
        return self.lift_waypoints_2d_to_3d(pcd_ret)

    def lift_waypoints_2d_to_3d(self, pcd_ret: dict) -> torch.Tensor:
        waypoints_3d = []
        for waypoint_2d in self.waypoints_2d:
            point_3d = pcd_ret["point_map"][self.img_order[self.camera_view], waypoint_2d[1], waypoint_2d[0]]
            waypoints_3d.append(point_3d)
        ## warning: convert list to tensor is extremely slow,
        ## convert to numpy array first
        # return torch.tensor(np.array(waypoints_3d)).to("cuda")
        return torch.tensor(waypoints_3d).to("cuda")


class WaypointsFrom2DSemantic(Waypoints):
    def __init__(self, u, v, camera_view="left", threshold_distance=0.01, num_guided=2):
        self.camera_view = camera_view
        self.img_order = {"left": 0, "right": 1, "overhead": 2}
        self.u = u
        self.v = v
        super().__init__(threshold_distance, num_guided)

    def is_active(self, **kwargs) -> bool:
        return True

    def get_waypoints_3d(self, pcd_ret: dict, **kwargs) -> torch.Tensor:
        return self.lift_waypoints_2d_to_3d(pcd_ret)

    def lift_waypoints_2d_to_3d(self, pcd_ret: dict) -> torch.Tensor:
        waypoints_3d = []
        point_3d = pcd_ret["point_map"][self.img_order[self.camera_view], self.v, self.u]
        waypoints_3d = [
            point_3d
        ]  ## HACK: Tim hack, always follow the first waypoint which is the contact point
        ## warning: convert list to tensor is extremely slow,
        ## convert to numpy array first
        # return torch.tensor(np.array(waypoints_3d)).to("cuda")
        return torch.tensor(waypoints_3d).to("cuda").expand(100, -1, -1)


import requests


class WaypointsFrom2DSemanticAuto(Waypoints):
    def __init__(self, camera_view="left", threshold_distance=0.01, num_guided=2):
        self.camera_view = camera_view
        self.img_order = {"left": 0, "right": 1, "overhead": 2}
        self.base_url = "http://10.102.212.31:8765"
        super().__init__(threshold_distance, num_guided)

    def is_active(self, **kwargs) -> bool:
        return True

    def get_waypoints_3d(self, observation, pcd_ret, **kwargs) -> torch.Tensor:
        return self.lift_waypoints_2d_to_3d(observation, pcd_ret)

    def lift_waypoints_2d_to_3d(self, observation, pcd_ret) -> torch.Tensor:
        ## NOTE: manual
        subtask = "put it in the bowl closer to Jensen Huang"
        if self.camera_view == "right":
            img = observation.right_image[0].permute(1, 2, 0).cpu().numpy()
        elif self.camera_view == "left":
            img = observation.left_image[0].permute(1, 2, 0).cpu().numpy()
        elif self.camera_view == "overhead":
            img = observation.overhead_image[0].permute(1, 2, 0).cpu().numpy()
        else:
            raise ValueError(f"Invalid camera view: {self.camera_view}")
        pay_load = {"subtask": subtask, "img": img}
        r = requests.post(f"{self.base_url}/pointing", json=pay_load, timeout=30)
        waypoints_3d = []
        for waypoint_2d in [(self.u, self.v)]:
            point_3d = pcd_ret["point_map"][self.img_order[self.camera_view], waypoint_2d[1], waypoint_2d[0]]
            waypoints_3d.append(point_3d)
        ## warning: convert list to tensor is extremely slow,
        ## convert to numpy array first
        # return torch.tensor(np.array(waypoints_3d)).to("cuda")
        return torch.tensor(waypoints_3d).to("cuda")


def get_waypoints_module(guidance_config):
    extra_config = guidance_config.extra_config
    if extra_config["waypoints_type"] == "2d":
        return WaypointsFrom2D(
            extra_config["waypoints_2d_path"],
            extra_config["camera_view"],
            extra_config["threshold_distance"],
            guidance_config.num_guided,
        )
    elif extra_config["waypoints_type"] == "3d":
        return TimWaypointsFrom3D(
            extra_config["waypoints_3d_path"], 
            extra_config["threshold_distance"], 
            guidance_config.num_guided,
            extra_config["camera_view"],
            tether_url=extra_config.get("tether_url", None),
            min_subtask_steps=extra_config.get("min_subtask_steps", 10),
        )
    elif extra_config["waypoints_type"] == "semantic_2d":
        return WaypointsFrom2DSemantic(
            extra_config["waypoints_u"],
            extra_config["waypoints_v"],
            extra_config["camera_view"],
        )
    else:
        raise ValueError(f"Invalid waypoints type: {extra_config['waypoints_type']}")
