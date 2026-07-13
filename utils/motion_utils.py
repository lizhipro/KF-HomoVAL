import numpy as np
import cv2
import math
from scipy.spatial.transform import Rotation as R


def p_to_H(p):
    if len(p.shape) < 3:
        p = np.expand_dims(p, 0)
    batch_sz, _, _ = p.shape
    batch_one = np.zeros((batch_sz, 1, 1))
    p_ = np.concatenate((p, batch_one), axis=1)
    iden = np.tile(np.eye(3), (batch_sz, 1, 1))
    H = np.reshape(p_, (batch_sz, 3, 3)) + iden

    return H


def H_to_p(H):
    if len(H.shape) < 3:
        H = np.expand_dims(H, 0)
    batch_sz, _, _ = H.shape
    H = H / np.reshape(H[:, 2, 2], (-1, 1, 1))
    iden = np.tile(np.eye(3), (batch_sz, 1, 1))
    p = np.reshape(H - iden, (batch_sz, 9, 1))
    p = p[:, 0:-1, :]

    return p


def load_P(P_loc):
    P_all_inv = np.genfromtxt(P_loc, delimiter=',')

    # input motion parameters are assumed to be not based on sampling
    # but based on coordinate transformation, therefore neeed to invert

    # 求得 P_village 中运动参数对应单应阵的逆对应的运动参数，P_init是第一个，P是后16个
    H_all_inv = p_to_H(np.expand_dims(P_all_inv, axis=2))
    H_all = np.linalg.inv(H_all_inv)
    P_all = H_to_p(H_all)
    P_init = P_all[0, :]
    P = P_all[1:, :]

    P_init = np.expand_dims(P_init, axis=0)

    return P_init, P


def load_P_orb(P_loc):
    P_all_inv = np.genfromtxt(P_loc, delimiter=',')

    # input motion parameters are assumed to be not based on sampling
    # but based on coordinate transformation, therefore neeed to invert

    P_all_inv = np.expand_dims(P_all_inv, axis=2)

    # 求得 P_village 中运动参数对应单应阵的逆对应的运动参数，P_init是第一个，P是后16个
    # H_all_inv = p_to_H(np.expand_dims(P_all_inv, axis=2))
    # H_all = np.linalg.inv(H_all_inv)
    # P_all = H_to_p(H_all)
    P_init = P_all_inv[0, :]
    P = P_all_inv[1:, :]

    P_init = np.expand_dims(P_init, axis=0)

    return P_init, P


def scale_P(P, s):
    S = np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]])
    S_tile = np.tile(S, (P.shape[0], 1, 1))
    H_unscale = p_to_H(P)
    H_scale = S_tile @ H_unscale @ np.linalg.inv(S_tile)
    P_scale = H_to_p(H_scale)

    return P_scale


def scale_p_22(P, s):
    H_unscale = p_to_H(P)
    S = np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]])
    S_tile = np.tile(S, (P.shape[0], 1, 1))
    H_scale = H_unscale @ S_tile
    P_scale = H_to_p(H_scale)

    return P_scale


def compute_relative_transform(T_i, T_0):
    """Compute T_i0 = T_i * inv(T_0)"""
    R_i, t_i = T_i[:3, :3], T_i[:3, 3]
    R_0, t_0 = T_0[:3, :3], T_0[:3, 3]

    R_i0 = R_i @ R_0.T
    t_i0 = t_i - R_i @ R_0.T @ t_0

    return R_i0, t_i0


def pose_to_homograph(T_list, n0, d0, K):
    """
    T_list: list of (4x4) SE(3) matrices, [T_0, T_1, ..., T_n]
    n0: 3x1 plane normal in T_0 frame
    d0: scalar distance
    K: 3x3 camera intrinsic
    """
    K_inv = np.linalg.inv(K)
    H_list = []

    T_0 = T_list[0]
    H_i_1 = np.eye(3)
    scale = []
    xy = []
    scale_delta = []
    H_tmp = np.eye(3)
    H_list.append(H_i_1)
    scale_delta.append(1)
    for i in range(1, T_list.shape[0]):
        R_i0, t_i0 = compute_relative_transform(T_list[i], T_0)

        # p_i = H_i * p_0
        # p_i = H_i * H_0 * p_M
        # R_i0 = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]) @ R_i0
        t_i0 = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 0]]) @ t_i0
        yaw = np.arctan2(R_i0[1, 0], R_i0[0, 0])
        R_yaw = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw),  np.cos(yaw), 0],
            [0,            0,           1]
        ])
        H_i = K @ (R_yaw - (t_i0[:, np.newaxis] @
                   n0[np.newaxis, :]) / d0) @ K_inv
        H_i = H_i / H_i[-1, -1]
        scale.append(np.sqrt(H_i[0, 0] * H_i[0, 0] + H_i[0, 1] * H_i[0, 1]))
        H_tmp = np.linalg.inv(H_i)
        H_tmp = H_tmp / H_tmp[-1, -1]
        scale_delta.append(
            np.sqrt(H_tmp[0, 0] * H_tmp[0, 0] + H_tmp[0, 1] * H_tmp[0, 1]))

        delta_H = H_i @ np.linalg.inv(H_i_1)
        delta_H = delta_H / delta_H[-1, -1]

        xy.append([H_tmp[0, -1], H_tmp[1, -1]])
        H_list.append(delta_H)
        H_i_1 = H_i

    H_list = np.array(H_list)

    return H_list


def test_homograph(data_config, H_list):
    pass


def calc_distance(positions):
    diffs = np.diff(positions, axis=0)
    # 每段距离
    segment_lengths = np.linalg.norm(diffs, axis=1)
    # 总距离
    total_distance = np.sum(segment_lengths)

    return total_distance


def get_pos(kf_s, data_config):
    x, y, dx, dy, theta, a, p, q = kf_s
    c, s_ = np.cos(theta), np.sin(theta)
    H = np.array([
        [a*c + x*p,  -a*s_ + x*q, x],
        [a*s_ + y*p,  a*c + y*q,  y],
        [p, q, 1]
    ])
    k_u = np.array([
        [data_config['fu'] * data_config["opt_img_height"] / 1536, 0, 0],
        [0, data_config['fv'] * data_config["opt_img_height"] / 1536, 0],
        [0, 0, 1]
    ])
    k_s = np.array([
        [1/data_config['map_resolution'], 0, 0],
        [0, 1/data_config['map_resolution'], 0],
        [0, 0, 1]
    ])

    H = np.linalg.inv(H)

    H = H @ k_s
    H = H @ np.linalg.inv(k_u)

    retval, rotations, translations, normals = cv2.decomposeHomographyMat(
        H, k_u)

    max_innerProd = 0
    ans_tranlations = None
    for i in range(retval):
        if normals[i][-1] < 0:
            innerProd = np.array(
                [x, y]) @ (-np.linalg.inv(rotations[i]) @ translations[i])[:-1]
            if innerProd > max_innerProd:
                ans_tranlations = (-np.linalg.inv(
                    rotations[i]) @ translations[i])[:-1]
                max_innerProd = innerProd

    return ans_tranlations.reshape(-1) / data_config['map_resolution']


def get_incremental_pose(vo_data):
    """
    输入:
        vo_data: np.ndarray, shape=(N, 8), [ts, x, y, z, qx, qy, qz, qw]
    输出:
        incremental_pose: list of dict
            每个元素包含: {'ts': ..., 'dx': ..., 'dy': ..., 'dz': ...,
                'droll': ..., 'dpitch': ..., 'dyaw': ...}
    """
    vo_ts = vo_data[:, 0]
    vo_pos = vo_data[:, 1:4]
    vo_quat = vo_data[:, 4:8]  # qx, qy, qz, qw

    incremental_pose = []

    for i in range(1, len(vo_data)):
        dt = vo_ts[i] - vo_ts[i-1]  # 时间戳，可根据需要使用或返回
        # 位置增量
        if abs(dt - 0.5) > 0.1:
            continue

        delta_pos = vo_pos[i] - vo_pos[i-1]

        # 四元数增量: q_rel = q_prev^-1 * q_curr
        r_prev = R.from_quat(vo_quat[i-1])  # SciPy顺序: [x, y, z, w]
        r_curr = R.from_quat(vo_quat[i])

        # Δp_local ​= Ri−1^⊤ * ​Δp_world​
        delta_pos = r_prev.inv().apply(delta_pos)

        r_rel = r_prev.inv() * r_curr
        droll, dpitch, dyaw = r_rel.as_euler('ZYX', degrees=False)

        incremental_pose.append([
            vo_ts[i], delta_pos[0], delta_pos[1], delta_pos[2],
            droll, dpitch, dyaw
        ])

    return incremental_pose


def main():
    data = np.loadtxt(
        "/mnt/d/Pride/低空经济/视觉定位/数据集/aerialVL/VAL/long_trajtr/2023-03-18-12-18-25/Trajectory_orb_TUM_cam0.txt")
    positions = data[:, 1:4]
    quaternions = data[:, 4:8]  # qx, qy, qz, qw

    T_list = np.zeros((len(positions), 4, 4))
    T_list[:] = np.eye(4)

    for i, (pos, quat) in enumerate(zip(positions, quaternions)):  # 每10帧画一个局部坐标轴
        r = R.from_quat(quat)
        rot_matrix = r.as_matrix()
        T_list[i, :-1, :-1] = rot_matrix
        T_list[i, :-1, -1] = pos

    n0 = np.array([0.0, 0.0, 1.0])
    d0 = -1.0
    K = np.array([
        [1195.0521207906766, 0, 1002.6733832886946],
        [0, 1182.9630662142304, 750.2384365311531],
        [0, 0, 1]
    ])
    H_list = pose_to_homograph(T_list, n0, d0, K)


def test_incre_pose():
    vo_data = np.loadtxt("aerialVL/ST01/Trajectory_orb_TUM_cam0.txt")
    incremental_pose = get_incremental_pose(vo_data)
    import matplotlib.pyplot as plt

    plt.figure()
    plt.plot(np.diff(np.array(incremental_pose)[:, 0]))
    plt.show()

    print("--- end ---")


def warp_map(map, H_mk, out_size=(128, 128)):
    # H_mk = motion_utils.p_to_H(p_mk)
    H = np.linalg.inv(H_mk).astype(np.float32)

    h, w = map.shape[:2]
    cx, cy = w // 2, h // 2

    # 平移到原点
    T_toOrigin = np.array([[1, 0, -cx],
                           [0, 1, -cy],
                           [0, 0, 1]], dtype=np.float32)
    # 输出中心平移到(64, 64)
    ox, oy = out_size[1] // 2, out_size[0] // 2
    T_toCenter = np.array([[1, 0, ox],
                           [0, 1, oy],
                           [0, 0, 1]], dtype=np.float32)

    # 最终H
    H_new = T_toCenter @ H @ T_toOrigin
    warped_map = cv2.warpPerspective(map, H_new, (out_size[1], out_size[0]))
    # warped_map_ten = torch.from_numpy(warped_map.astype(int))

    M_tmpl = np.zeros((1, 3, *out_size))
    M_tmpl[0] = np.transpose(warped_map, (2, 0, 1)).astype(int)

    return M_tmpl


def lag_log_to_pix_pos(M, gps_target, map_up_left, map_bottom_right):
    # for village dataset
    if math.isnan(gps_target[0]) or math.isnan(gps_target[1]):
        return [0, 0]
    if type(M) == np.ndarray:
        h, w, c = M.shape
    else:
        w, h = M.size()
    target_lag = gps_target[0]
    target_log = gps_target[1]
    map_lag_1 = map_up_left[0]
    map_lag_2 = map_bottom_right[0]
    map_log_1 = map_up_left[1]
    map_log_2 = map_bottom_right[1]
    target_pix_pos_x = w * ((target_lag - map_lag_1) / (map_lag_2 - map_lag_1))
    target_pix_pos_y = h * ((target_log - map_log_1) / (map_log_2 - map_log_1))
    return np.array([abs(target_pix_pos_x), abs(target_pix_pos_y)])


if __name__ == "__main__":
    test_incre_pose()
