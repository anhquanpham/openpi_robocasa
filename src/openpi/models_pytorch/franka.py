import numpy as np
import torch


lookup_table = torch.tensor(
    [
        [0.00292, 0.00269, 0.00717, -0.0128, 0.00292, 0.00269, 0.00717, -0.0128],
        [0.163, 0.00228, 0.166, -0.163, 0.163, 0.00228, 0.166, -0.163],
        [0.323, 0.0019, 0.325, -0.314, 0.323, 0.0019, 0.325, -0.314],
        [0.482, 0.00155, 0.484, -0.466, 0.482, 0.00155, 0.484, -0.466],
        [0.642, 0.00123, 0.644, -0.619, 0.642, 0.00123, 0.644, -0.619],
        [0.797, 0.00456, 0.795, -0.791, 0.797, 0.00456, 0.795, -0.791],
    ]
)

lookup_table_torch = lookup_table


def action2joint(action):
    """
    action = N, 1 or N, in [0, 1]
    return: N, 8
    """
    if len(action.shape) == 2:
        action = action[:, 0]
    action_index = torch.clamp(action * 6, 0, 5).long()
    output = lookup_table_torch[action_index]
    if hasattr(action, "device"):
        output = output.to(action.device)
    return output


class FK:
    def __init__(self):
        self.joints = torch.tensor(
            [
                [0, 0, 0],
                [0, 0.192, 0],
                [0, 0, 0],
                [-0.0825, 0.121, 0],
                [-0.0825, 0, 0],
                [0, 0.259, 0],
                [-0.088, -0.015, 0],
                [0, 0, -0.159],
            ],
            dtype=torch.float32,
        )
        # Add homogeneous coordinate
        self.joints = torch.cat((self.joints, torch.ones((8, 1))), dim=1)

    def forward(self, q):
        """
        INPUT:
        q - 1x7 or 7, vector of joint angles [q0, q1, q2, q3, q4, q5, q6]

        OUTPUTS:
        jointPositions - 8 x 3 matrix, where each row corresponds to a rotational joint of the robot or end effector
                  Each row contains the [x,y,z] coordinates in the world frame of the respective joint's center in meters.
                  The base of the robot is located at [0,0,0].
        T0e       - a 4 x 4 homogeneous transformation matrix,
                  representing the end effector frame expressed in the
                  world frame
        """
        if isinstance(q, np.ndarray):
            q = torch.tensor(q, dtype=torch.float32)

        # Unpack joint angles
        t1, t2, t3, t4, t5, t6, t7 = q
        t4 = -t4

        # Build transformation matrices in a differentiable way.
        A17 = torch.zeros((7, 4, 4), device=q.device, dtype=q.dtype)

        # Pre-compute sines and cosines
        c1, s1 = torch.cos(t1), torch.sin(t1)
        c2, s2 = torch.cos(t2), torch.sin(t2)
        c3, s3 = torch.cos(t3), torch.sin(t3)
        t4_mod = t4 - torch.pi
        c4, s4 = torch.cos(t4_mod), torch.sin(t4_mod)
        c5, s5 = torch.cos(t5), torch.sin(t5)
        t6_mod = t6 - torch.pi
        c6, s6 = torch.cos(t6_mod), torch.sin(t6_mod)
        t7_mod = t7 - torch.pi / 4
        c7, s7 = torch.cos(t7_mod), torch.sin(t7_mod)

        # A1
        A17[0, 0, 0] = c1
        A17[0, 0, 2] = -s1
        A17[0, 1, 0] = s1
        A17[0, 1, 2] = c1
        A17[0, 2, 1] = -1.0
        A17[0, 2, 3] = 0.333
        A17[0, 3, 3] = 1.0

        # A2
        A17[1, 0, 0] = c2
        A17[1, 0, 2] = s2
        A17[1, 1, 0] = s2
        A17[1, 1, 2] = -c2
        A17[1, 2, 1] = 1.0
        A17[1, 3, 3] = 1.0

        # A3
        A17[2, 0, 0] = c3
        A17[2, 0, 2] = -s3
        A17[2, 0, 3] = 0.0825 * c3
        A17[2, 1, 0] = s3
        A17[2, 1, 2] = c3
        A17[2, 1, 3] = 0.0825 * s3
        A17[2, 2, 1] = -1.0
        A17[2, 2, 3] = 0.316
        A17[2, 3, 3] = 1.0

        # A4
        A17[3, 0, 0] = c4
        A17[3, 0, 2] = -s4
        A17[3, 0, 3] = 0.0825 * c4
        A17[3, 1, 0] = s4
        A17[3, 1, 2] = c4
        A17[3, 1, 3] = 0.0825 * s4
        A17[3, 2, 1] = -1.0
        A17[3, 3, 3] = 1.0

        # A5
        A17[4, 0, 0] = c5
        A17[4, 0, 2] = -s5
        A17[4, 1, 0] = s5
        A17[4, 1, 2] = c5
        A17[4, 2, 1] = -1.0
        A17[4, 2, 3] = 0.384
        A17[4, 3, 3] = 1.0

        # A6
        A17[5, 0, 0] = c6
        A17[5, 0, 2] = s6
        A17[5, 0, 3] = 0.088 * c6
        A17[5, 1, 0] = s6
        A17[5, 1, 2] = -c6
        A17[5, 1, 3] = 0.088 * s6
        A17[5, 2, 1] = 1.0
        A17[5, 3, 3] = 1.0

        # A7
        A17[6, 0, 0] = c7
        A17[6, 0, 1] = -s7
        A17[6, 1, 0] = s7
        A17[6, 1, 1] = c7
        A17[6, 2, 2] = 1.0
        A17[6, 2, 3] = 0.21
        A17[6, 3, 3] = 1.0

        transforms = [torch.eye(4, device=q.device, dtype=q.dtype)]
        for i in range(7):
            next_transform = torch.matmul(transforms[-1], A17[i])
            transforms.append(next_transform)
        T0e = transforms[7]

        positions_list_homogeneous = []
        for i in range(7):
            pos_homogeneous = torch.matmul(transforms[i + 1], self.joints[i + 1])
            positions_list_homogeneous.append(pos_homogeneous)
        end_effector_pos_homogeneous = T0e[:, 3]
        positions_list_homogeneous.append(end_effector_pos_homogeneous)
        jointPositions_homogeneous = torch.stack(positions_list_homogeneous)
        jointPositions = jointPositions_homogeneous[:, 0:3]

        return jointPositions, T0e


class FK_batch:
    def __init__(self, tip_offset=0.0):
        self.joints = torch.tensor(
            [
                [0, 0, 0],
                [0, 0.192, 0],
                [0, 0, 0],
                [-0.0825, 0.121, 0],
                [-0.0825, 0, 0],
                [0, 0.259, 0],
                [-0.088, -0.015, 0],
                [0, 0, -0.159],
            ],
            dtype=torch.float32,
        )
        # Add homogeneous coordinate
        self.joints = torch.cat((self.joints, torch.ones((8, 1))), dim=1)
        self.tip_offset = tip_offset

    def forward(self, q, all_trans=False):
        """
        INPUT:
        q - N x 7 tensor of joint angles [q0, q1, q2, q3, q4, q5, q6]

        OUTPUTS:
        jointPositions - N x 8 x 3 matrix.
        T0e            - N x 4 x 4 homogeneous transformation matrices.
        """
        if isinstance(q, np.ndarray):
            q = torch.tensor(q, dtype=torch.float32)

        if q.dim() == 1:
            q = q.unsqueeze(0)

        N = q.shape[0]
        self.joints = self.joints.to(q.device)

        t1, t2, t3, t4, t5, t6, t7 = q.unbind(dim=1)
        t4 = -t4

        A17 = torch.zeros((N, 7, 4, 4), device=q.device, dtype=q.dtype)

        c1, s1 = torch.cos(t1), torch.sin(t1)
        c2, s2 = torch.cos(t2), torch.sin(t2)
        c3, s3 = torch.cos(t3), torch.sin(t3)
        t4_mod = t4 - torch.pi
        c4, s4 = torch.cos(t4_mod), torch.sin(t4_mod)
        c5, s5 = torch.cos(t5), torch.sin(t5)
        t6_mod = t6 - torch.pi
        c6, s6 = torch.cos(t6_mod), torch.sin(t6_mod)
        t7_mod = t7 - torch.pi / 4
        c7, s7 = torch.cos(t7_mod), torch.sin(t7_mod)

        # A1
        A17[:, 0, 0, 0] = c1
        A17[:, 0, 0, 2] = -s1
        A17[:, 0, 1, 0] = s1
        A17[:, 0, 1, 2] = c1
        A17[:, 0, 2, 1] = -1.0
        A17[:, 0, 2, 3] = 0.333
        A17[:, 0, 3, 3] = 1.0

        # A2
        A17[:, 1, 0, 0] = c2
        A17[:, 1, 0, 2] = s2
        A17[:, 1, 1, 0] = s2
        A17[:, 1, 1, 2] = -c2
        A17[:, 1, 2, 1] = 1.0
        A17[:, 1, 3, 3] = 1.0

        # A3
        A17[:, 2, 0, 0] = c3
        A17[:, 2, 0, 2] = -s3
        A17[:, 2, 0, 3] = 0.0825 * c3
        A17[:, 2, 1, 0] = s3
        A17[:, 2, 1, 2] = c3
        A17[:, 2, 1, 3] = 0.0825 * s3
        A17[:, 2, 2, 1] = -1.0
        A17[:, 2, 2, 3] = 0.316
        A17[:, 2, 3, 3] = 1.0

        # A4
        A17[:, 3, 0, 0] = c4
        A17[:, 3, 0, 2] = -s4
        A17[:, 3, 0, 3] = 0.0825 * c4
        A17[:, 3, 1, 0] = s4
        A17[:, 3, 1, 2] = c4
        A17[:, 3, 1, 3] = 0.0825 * s4
        A17[:, 3, 2, 1] = -1.0
        A17[:, 3, 3, 3] = 1.0

        # A5
        A17[:, 4, 0, 0] = c5
        A17[:, 4, 0, 2] = -s5
        A17[:, 4, 1, 0] = s5
        A17[:, 4, 1, 2] = c5
        A17[:, 4, 2, 1] = -1.0
        A17[:, 4, 2, 3] = 0.384
        A17[:, 4, 3, 3] = 1.0

        # A6
        A17[:, 5, 0, 0] = c6
        A17[:, 5, 0, 2] = s6
        A17[:, 5, 0, 3] = 0.088 * c6
        A17[:, 5, 1, 0] = s6
        A17[:, 5, 1, 2] = -c6
        A17[:, 5, 1, 3] = 0.088 * s6
        A17[:, 5, 2, 1] = 1.0
        A17[:, 5, 3, 3] = 1.0

        # A7
        A17[:, 6, 0, 0] = c7
        A17[:, 6, 0, 1] = -s7
        A17[:, 6, 1, 0] = s7
        A17[:, 6, 1, 1] = c7
        A17[:, 6, 2, 2] = 1.0
        A17[:, 6, 2, 3] = 0.21 + self.tip_offset
        A17[:, 6, 3, 3] = 1.0

        T = torch.eye(4, device=q.device, dtype=q.dtype).expand(N, 4, 4)
        transforms = [T]
        for i in range(7):
            T = T @ A17[:, i]
            transforms.append(T)

        T0e = transforms[-1]

        T_stack = torch.stack(transforms[1:8], dim=1)  # (N, 7, 4, 4)
        j_stack = self.joints[1:8, :]
        j_stack_reshaped = j_stack.unsqueeze(0).unsqueeze(-1)  # (1, 7, 4, 1)
        positions_7_homogeneous = (T_stack @ j_stack_reshaped).squeeze(-1)
        end_effector_pos_homogeneous = T0e[:, :, 3].unsqueeze(1)
        jointPositions_homogeneous = torch.cat([positions_7_homogeneous, end_effector_pos_homogeneous], dim=1)
        jointPositions = jointPositions_homogeneous[:, :, :3]

        if all_trans:
            return jointPositions, transforms
        return jointPositions, T0e
