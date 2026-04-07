import numpy as np
import requests
import torch


class TetherClient:
    def __init__(self, base_url: str):
        self.base_url = base_url

    def _img_to_list(self, img_tensor):
        """(1, 3, H, W) float tensor -> (H, W, 3) uint8 list for JSON."""
        arr = img_tensor[0].permute(1, 2, 0).cpu().float()  # (H, W, 3)
        vmin, vmax = float(arr.min()), float(arr.max())
        if vmax > 1.5:
            arr = arr / 255.0
        elif vmin < -0.1:
            mean = torch.tensor([0.485, 0.456, 0.406])
            std  = torch.tensor([0.229, 0.224, 0.225])
            arr  = arr * std + mean
        arr_uint8 = (arr.clamp(0.0, 1.0).numpy() * 255).astype(np.uint8)
        print(f"[TETHER] img stats: shape={arr_uint8.shape}  "
              f"min={arr_uint8.min()}  max={arr_uint8.max()}  "
              f"mean={arr_uint8.mean():.1f}  (orig range [{vmin:.3f}, {vmax:.3f}])")
        return arr_uint8.tolist()

    def check_trajectory(self, observation):
        """Send current images to Tether server and get updated waypoints if changed.

        Returns:
            (changed: bool, waypoints: torch.Tensor (N, 3) on cuda, or None if unchanged)
        """
        print(f"\n{'='*60}")
        print(f"[TETHER] Connecting to {self.base_url}/check_trajectory ...")
        print(f"{'='*60}")

        payload = {
            "left_image": self._img_to_list(observation.left_image),
            "right_image": self._img_to_list(observation.right_image),
        }
        r = requests.post(f"{self.base_url}/check_trajectory", json=payload, timeout=300)
        result = r.json()

        changed = result.get("changed", False)
        waypoints_raw = result.get("waypoints", None)

        print(f"[TETHER] Response status : {r.status_code}")
        print(f"[TETHER] Changed         : {changed}")
        if changed and waypoints_raw is not None:
            waypoints = torch.tensor(waypoints_raw, dtype=torch.float32).to("cuda")
            print(f"[TETHER] New waypoints   : {waypoints.shape} points")
            print(f"[TETHER] First waypoint  : {waypoints[0].tolist()}")
            print(f"[TETHER] Last waypoint   : {waypoints[-1].tolist()}")
            print(f"{'='*60}\n")
            return True, waypoints

        print(f"[TETHER] Waypoints unchanged.")
        print(f"{'='*60}\n")
        return False, None
