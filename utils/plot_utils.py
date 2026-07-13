from cycler import cycler
import matplotlib
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
import cv2
import json5
import pandas as pd
sys.path.append(os.path.abspath("."))
from utils import img_utils  # NOQA: E402
from utils import motion_utils  # NOQA: E402

# matplotlib.use('Qt5Agg')
plt.style.use('default')
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 16
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['grid.color'] = 'lightgray'
plt.rcParams['axes.grid'] = True

custom_colors = ['#000000', '#1f77b4',
                 '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8C564B', '#E377C2', '#BCBD22', '#4DBEEE', '#17BECF']

# custom_colors = ['#1f77b4',
#                  '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8C564B', '#E377C2', '#BCBD22', '#4DBEEE', '#17BECF']

plt.rcParams['axes.prop_cycle'] = cycler(color=custom_colors)


def plot_warp(axs, t, tmpl, tmpl_warp, img, tmpl_update=None):
    side_margin = 0.15
    top_margin = 0.15
    targ_box = np.array([
        [tmpl.shape[3] * side_margin,
            tmpl.shape[2] * top_margin],
        [tmpl.shape[3] * (1 - side_margin),
         tmpl.shape[2] * top_margin],
        [tmpl.shape[3] * (1 - side_margin),
         tmpl.shape[2] * (1 - side_margin)],
        [tmpl.shape[3] * side_margin,
         tmpl.shape[2] * (1 - side_margin)],
        [tmpl.shape[3] * side_margin,
         tmpl.shape[2] * side_margin],
        [tmpl.shape[3] * (1 - side_margin),
         tmpl.shape[2] * (1 - side_margin)],
    ])

    axs[0].set_title('M{:d}'.format(t))
    axs[0].imshow(img_utils.plt_axis_match_np(
        tmpl[0, :, :, :]))
    # axs[0].plot(targ_box[:, 0], targ_box[:, 1], 'r-')
    # axs[0].plot(round(tmpl.shape[3]/2),
    #             round(tmpl.shape[2]/2), 'ro')
    axs[0].axis('off')

    axs[1].set_title('M{:d} Warp'.format(t))

    axs[1].imshow(img_utils.plt_axis_match_np(tmpl_warp[0, :, :, :]))
    # plt.plot(tmpl_warp.shape[3]/2, tmpl_warp.shape[2]/2, 'ro')
    # axs[1].plot(targ_box[:, 0], targ_box[:, 1], 'r-')
    # axs[1].plot(round(tmpl.shape[3] / 2),
    #             round(tmpl.shape[2] / 2), 'ro')
    axs[1].axis('off')

    axs[2].imshow(img_utils.plt_axis_match_np(img))
    # plt.plot(I_org_2x.shape[3]/2, I_org_2x.shape[2]/2, 'ro')
    # axs[2].plot(targ_box[:, 0], targ_box[:, 1], color='#4472C4', linestyle='-')
    # axs[2].plot(round(tmpl.shape[3] / 2),
    #             round(tmpl.shape[2] / 2), 'o', color='#4472C4')
    axs[2].set_title('I{:d}'.format(t))
    axs[2].axis('off')

    if tmpl_update is not None:
        axs[3].set_title('M{:d} Updated'.format(t))

        axs[3].imshow(img_utils.plt_axis_match_np(tmpl_update[0, :, :, :]))
        # plt.plot(tmpl_warp.shape[3]/2, tmpl_warp.shape[2]/2, 'ro')
        # axs[3].plot(targ_box[:, 0], targ_box[:, 1], 'r-')
        # axs[3].plot(round(tmpl_update.shape[3] / 2),
        #             round(tmpl_update.shape[2] / 2), 'ro')
        axs[3].axis('off')

    plt.tight_layout()


def plot_euroc_pose(positions, quaternions):

    # === 可视化轨迹和局部坐标系 ===
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
            label="Trajectory", color="black")

    scale = 0.5  # 局部坐标轴缩放比例
    for pos, quat in zip(positions[::10], quaternions[::10]):  # 每10帧画一个局部坐标轴
        r = R.from_quat(quat)
        rot_matrix = r.as_matrix()
        x_axis = rot_matrix[:, 0] * scale
        y_axis = rot_matrix[:, 1] * scale
        z_axis = rot_matrix[:, 2] * scale
        # ax.quiver(pos[0], pos[1], pos[2], x_axis[0],
        #           x_axis[1], x_axis[2], color='r')
        # ax.quiver(pos[0], pos[1], pos[2], y_axis[0],
        #           y_axis[1], y_axis[2], color='g')
        # ax.quiver(pos[0], pos[1], pos[2], z_axis[0],
        #           z_axis[1], z_axis[2], color='b')

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("Trajectory with Local Coordinate Axes")
    ax.legend()
    plt.show()


def calc_metrics(err_2d_rms, poses_gt):
    success_rate = np.sum(
        err_2d_rms < 25) / len(err_2d_rms)
    err_2d_valid = err_2d_rms[err_2d_rms < 50]
    mle = np.nanmean(err_2d_valid)
    std = np.nanstd(err_2d_valid)

    traj_len = len(err_2d_rms)
    ctl = motion_utils.calc_distance(
        poses_gt[:traj_len])

    return traj_len, success_rate, mle, std, ctl


def plot_kf_homo_err(axs, positions, data_config):
    # make sure the length of trajs in positions are the same

    positions_gt = positions["positions_gt"]

    axs[0].plot([])
    axs[1].plot([])
    axs[2].plot([])

    start_idx = data_config["start_idx"]

    if "positions_homo" in positions:
        curr_poses = positions["positions_homo"]
        err_2d_homo = (positions_gt[:len(curr_poses)]-curr_poses) * \
            data_config["map_resolution"]
        err_2d_homo_rms = np.linalg.norm(err_2d_homo, axis=1)

        traj_len, success_rate, mle, std, ctl = calc_metrics(
            err_2d_homo_rms, positions_gt*data_config["map_resolution"])

        axs[0].plot(np.arange(start_idx, start_idx+traj_len),
                    err_2d_homo[:, 0], label="KF-HomoVAL", linewidth=3.0, ms=2.5)
        axs[1].plot(np.arange(start_idx, start_idx+traj_len),
                    err_2d_homo[:, 1], label="KF-HomoVAL", linewidth=3.0, ms=2.5)

        axs[2].plot(np.arange(start_idx, start_idx+traj_len), err_2d_homo_rms, '-',
                    label="KF-HomoVAL: MLE=%.2f±%.2fm, CTL=%.2fm, Success rate=%.2f" %
                    (mle, std, ctl, success_rate),
                    linewidth=2.0, ms=2.5)

    if "positions_wo_vo" in positions:
        curr_poses = positions["positions_wo_vo"]
        err_2d_wo_vo = (positions_gt[:len(curr_poses)]-curr_poses) * \
            data_config["map_resolution"]
        err_2d_wo_vo_rms = np.linalg.norm(err_2d_wo_vo, axis=1)

        traj_len, success_rate, mle, std, ctl = calc_metrics(
            err_2d_wo_vo_rms, positions_gt*data_config["map_resolution"])

        axs[0].plot(np.arange(start_idx, start_idx+traj_len),
                    err_2d_wo_vo[:, 0], label="KF-HomoVAL w/o VO", linewidth=3.0, ms=2.5)
        axs[1].plot(np.arange(start_idx, start_idx+traj_len),
                    err_2d_wo_vo[:, 1], label="KF-HomoVAL w/o VO", linewidth=3.0, ms=2.5)
        axs[2].plot(np.arange(start_idx, start_idx+traj_len), err_2d_wo_vo_rms, '-',
                    label="KF-HomoVAL w/o VO: MLE=%.2f±%.2fm, CTL=%.2fm" %
                    (mle, std, ctl),
                    linewidth=2.0, ms=2.5)

    if "positions_sim" in positions:
        curr_poses = positions["positions_sim"]
        err_2d_homo = (positions_gt[:len(curr_poses), :]-curr_poses) * \
            data_config["map_resolution"]
        err_2d_homo_rms = np.linalg.norm(err_2d_homo, axis=1)

        traj_len, success_rate, mle, std, ctl = calc_metrics(
            err_2d_homo_rms, positions_gt*data_config["map_resolution"])

        axs[0].plot(np.arange(start_idx, start_idx+traj_len),
                    err_2d_homo[:, 0], label="KF-SimVAL", linewidth=3.0, ms=2.5)
        axs[1].plot(np.arange(start_idx, start_idx+traj_len),
                    err_2d_homo[:, 1], label="KF-SimVAL", linewidth=3.0, ms=2.5)
        axs[2].plot(np.arange(start_idx, start_idx+traj_len), err_2d_homo_rms, '-',
                    label="KF-SimVAL: MLE=%.2f±%.2fm, CTL=%.2fm" %
                    (mle, std, ctl),
                    linewidth=2.0, ms=2.5)

    if "positions_dlk" in positions:
        curr_poses = positions["positions_dlk"][:, :]
        err_2d_dlk = (positions_gt[:len(curr_poses), :] -
                      curr_poses)*data_config["map_resolution"]
        err_2d_dlk_rms = np.linalg.norm(err_2d_dlk, axis=1)

        traj_len, success_rate, mle, std, ctl = calc_metrics(
            err_2d_dlk_rms, positions_gt*data_config["map_resolution"])

        axs[0].plot(np.arange(start_idx, start_idx+traj_len), err_2d_dlk[:, 0],
                    label="Deep-LK", linewidth=3.0, ms=2.5)
        axs[1].plot(np.arange(start_idx, start_idx+traj_len), err_2d_dlk[:, 1],
                    label="Deep-LK", linewidth=3.0, ms=2.5)
        axs[2].plot(np.arange(start_idx, start_idx+traj_len), err_2d_dlk_rms, '-',
                    label="Deep-LK: MLE=%.2f±%.2fm, CTL=%.2fm, Success rate=%.2f" %
                    (mle, std, ctl, success_rate),
                    linewidth=2.0, ms=2.5)

    if "positions_sp" in positions:
        curr_poses = positions["positions_sp"][:, :]
        err_2d_sp = (positions_gt[:len(curr_poses), :] -
                     curr_poses)*data_config["map_resolution"]
        err_2d_sp_rms = np.linalg.norm(err_2d_sp, axis=1)
        traj_len, success_rate, mle, std, ctl = calc_metrics(
            err_2d_sp_rms, positions_gt*data_config["map_resolution"])

        axs[0].plot(np.arange(start_idx, start_idx+traj_len), err_2d_sp[:, 0],
                    label="SuperPoint", linewidth=3.0, ms=2.5)
        axs[1].plot(np.arange(start_idx, start_idx+traj_len), err_2d_sp[:, 1],
                    label="SuperPoint", linewidth=3.0, ms=2.5)
        axs[2].plot(np.arange(start_idx, start_idx+traj_len), err_2d_sp_rms, '-',
                    label="SuperPoint: MLE=%.2f±%.2fm, CTL=%.2fm, Success rate=%.2f" %
                    (mle, std, ctl, success_rate),
                    linewidth=2.0, ms=2.5)

    axs[0].set_ylim([-50, 50])
    axs[1].set_ylim([-50, 50])
    axs[2].set_ylim([0.0, 50])
    axs[0].set_ylabel("X-axis Error [m]")
    axs[1].set_ylabel("Y-axis Error [m]")
    axs[2].set_ylabel("2D Localization Error [m]")
    axs[2].set_xlabel('Frame')

    # axs[0].legend(fontsize=14)
    # axs[1].legend(fontsize=14)
    axs[2].legend(fontsize=14)

    plt.tight_layout()


def plot_kf_homo_traj(ax, positions, data_config, map=False):

    positions_gt = positions["positions_gt"] * \
        data_config["map_resolution"]
    ax.plot(positions_gt[:, 0],
            positions_gt[:, 1], label="Ground Truth", linewidth=3.5)

    if "positions_homo" in positions:
        positions_homo = positions["positions_homo"] * \
            data_config["map_resolution"]
        ax.plot(positions_homo[:, 0],
                positions_homo[:, 1], markevery=10, label="KF-HomoVAL", linewidth=3.5)
    if "positions_wo_vo" in positions:
        positions_wo_vo = positions["positions_wo_vo"] * \
            data_config["map_resolution"]
        ax.plot(positions_wo_vo[:, 0],
                positions_wo_vo[:, 1], markevery=10, label="KF-HomoVAL (w/o VO)", linewidth=3.5)

    if "positions_sim" in positions:
        positions_homo = positions["positions_sim"] * \
            data_config["map_resolution"]
        ax.plot(positions_homo[:, 0],
                positions_homo[:, 1], markevery=10, label="KF-SimVAL", linewidth=3.5)
    if "positions_dlk" in positions:
        positions_homo = positions["positions_dlk"] * \
            data_config["map_resolution"]
        ax.plot(positions_homo[:, 0],
                positions_homo[:, 1], markevery=10, label="Deep-LK", linewidth=3.5)
    if "positions_sp" in positions:
        positions_sp = positions["positions_sp"] * \
            data_config["map_resolution"]
        ax.plot(positions_sp[:, 0],
                positions_sp[:, 1], markevery=10, label="SuperPoint", linewidth=3.5)

    ax.scatter(positions_gt[0, 0], positions_gt[0, 1],
               s=100, c='green', marker='^', label="Start", zorder=100)
    ax.scatter(positions_gt[-1, 0], positions_gt[-1, 1],
               s=100, c='red', marker='^', label="End", zorder=100)
    ax.legend()
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(False)
    plt.tight_layout()

    M = img_utils.load_map(data_config["map_loc"])
    map_h, map_w, _ = M.shape
    h = int(map_h*data_config["map_resolution"])
    w = int(map_w*data_config["map_resolution"])

    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)

    if map:
        ax.imshow(M, extent=[0, w, h, 0])

        white_layer = np.ones((100, 100, 4))  # RGBA
        white_layer[..., :3] = 1.0        # RGB 全白
        white_layer[..., 3] = 0.45       # A 通道透明度
        ax.axis('off')

        ax.imshow(white_layer, extent=[0, w, h, 0])  # 叠加白色透明前景


def plot_kf_homo_simu():
    res_csv = "aerialVL/simu/for paper/AerialVL_Simu_ihn-s0~e499-err.csv"
    df_res = pd.read_csv(res_csv)

    kfinv_res_file = "aerialVL/simu/for paper/result-AerialVL_Simu_ihn-s0~e499-err.npz"
    res = np.load(kfinv_res_file)

    dlk_res_file = "aerialVL/simu/for paper/result-AerialVL_Simu_dlk-s0~e499-err.npz"
    res_dlk = np.load(dlk_res_file)

    f_dataset = open("aerialVL/LT01/configLT-01.jsonc")
    # f_dataset = open("Village/config.jsonc")

    data_config = json5.load(f_dataset)

    positions_gt = res["positions_gt"][:, :]
    total_dist = motion_utils.calc_distance(
        positions_gt) * data_config["map_resolution"]

    # fig, ax2 = plt.subplots(1, 2, figsize=(12, 4), sharex=True)

    fig, axs = plt.subplots(3, 1, figsize=(7, 5), sharex=True)

    # axs = [ax2[0], ax, ax2[1]]

    axs[0].plot([], label="_nolegend_")
    axs[1].plot([], label="_nolegend_")
    axs[2].plot([], label="_nolegend_")
    axs[0].plot(
        df_res[['phi-est', 'phi', 'theta-est', 'theta']], 'o-', linewidth=1.5, ms=2.5)
    axs[0].legend(['Roll estimation', 'Roll', 'Pitch estimation',
                   'Pitch'], fontsize=14)
    axs[0].set_ylabel('Angle/rad')

    if "positions_opt" in res:
        positions_opt_sim = res_dlk["positions_opt"][:, :]
        err_2d_sim = (positions_gt-positions_opt_sim) * \
            data_config["map_resolution"]
        err_2d_sim_rms = np.linalg.norm(err_2d_sim, axis=1)

        # axs[1].plot(err_2d_sim, 'o-', label="KF-SimVAL", linewidth=1.5, ms=2.5)
        # axs[1].plot(err_2d_sim[:, 0], 'o-',
        #             label="KF-SimVAL", linewidth=1.5, ms=2.5)
        # axs[2].plot(err_2d_sim[:, 1], 'o-',
        #             label="KF-SimVAL", linewidth=1.5, ms=2.5)

    if "positions_opt_p" in res:
        positions_opt_p = res["positions_opt_p"][:, :]
        err_2d_p = (positions_gt-positions_opt_p) * \
            data_config["map_resolution"]
        err_2d_p_rms = np.linalg.norm(err_2d_p, axis=1)

        axs[1].plot(err_2d_p[:, 0], 'o-',
                    label="KF-HomoVAL", linewidth=1.5, ms=2.5)
        axs[2].plot(err_2d_p[:, 1], 'o-',
                    label="KF-HomoVAL", linewidth=1.5, ms=2.5)

        # axs[1].plot(err_2d_p, 'o-', label=["x", "y"], linewidth=1.5, ms=2.5)
        # axs[1].set_ylim([-5.0, 5.0])
        # axs[2].plot([])
        # axs[2].plot(err_2d_p_rms, 'o-', label="KF-HomoVAL: MLE=%.2f m" % np.mean(err_2d_p_rms),
        #             linewidth=1.5, ms=2.5)

    if "position_sw" in res:
        positions_opt_sw = res["positions_opt_sw"][:, :]
        err_2d_sw = (positions_gt[:len(positions_opt_sw), :] -
                     positions_opt_sw)*data_config["map_resolution"]
        err_2d_sw_rms = np.linalg.norm(err_2d_sw, axis=1)

        # axs[1].plot(err_2d_p, 'o-', label="Deep-LK", linewidth=1.5, ms=2.5)

    if "positions_opt_p" in res_dlk:
        positions_dlk = res_dlk["positions_opt_p"][:, :]
        err_2d_dlk = (positions_gt-positions_dlk) * \
            data_config["map_resolution"]
        err_2d_p_rms = np.linalg.norm(err_2d_dlk, axis=1)

        # axs[2].plot(err_2d_p_rms, 'o-', label="KF-SimVAL: MLE=%.2f m" % np.mean(err_2d_p_rms),
        #             linewidth=1.5, ms=2.5)
        # axs[2].set_ylim([0.0, 25.0])

    axs[1].set_ylim([-25.0, 25.0])
    axs[2].set_ylim([-25.0, 25.0])
    axs[1].set_ylabel("X-axis Error [m]")
    axs[2].set_ylabel("Y-axis Error [m]")
    axs[2].set_xlabel('Frame')
    # axs[0].set_xlabel('Frame')
    axs[1].legend(loc="lower right")
    axs[2].legend(loc="upper right")
    plt.tight_layout()

    fig, axs = plt.subplots(2, 2, figsize=(10, 6))
    axs = [axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]]
    axs[0].plot(df_res[['phi', 'phi-est']], '-', linewidth=2.5)
    axs[0].legend(['Ground Truth', 'KF-HomoVAL'],
                  loc="lower right", fontsize=14)
    axs[0].set_ylabel('Roll [rad]')
    axs[0].set_xlabel('Frame')
    axs[0].set_ylim([-0.25, 0.25])

    axs[1].plot(df_res[['theta', 'theta-est']], '-', linewidth=2.5)
    axs[1].legend(['Ground Truth', 'KF-HomoVAL'],
                  loc="lower right", fontsize=14)
    axs[1].set_ylabel('Pitch [rad]')
    axs[1].set_xlabel('Frame')
    axs[1].set_ylim([-0.25, 0.25])

    axs[2].plot([])
    axs[2].plot(err_2d_p[:, 0], '-', label="KF-HomoVAL", linewidth=2.5)
    axs[2].plot(err_2d_sim[:, 0], '-', label="KF-SimVAL", linewidth=2.5)
    axs[2].legend(loc="upper right", fontsize=14)
    axs[2].set_ylim([-25.0, 25.0])
    axs[2].set_ylabel("X-axis Error [m]")
    axs[2].set_xlabel('Frame')

    axs[3].plot([])
    axs[3].plot(err_2d_p[:, 1], '-', label="KF-HomoVAL", linewidth=2.5)
    axs[3].plot(err_2d_sim[:, 1], '-', label="KF-SimVAL", linewidth=2.5)
    axs[3].legend(loc="upper right", fontsize=14)
    axs[3].set_ylim([-25.0, 25.0])
    axs[3].set_ylabel("Y-axis Error [m]")
    axs[3].set_xlabel('Frame')

    for ax_ in axs:
        ax_.tick_params(axis='both', which='major', labelsize=14,
                        direction='in', top=True, right=True)
        ax_.grid(which='major', linestyle='-', linewidth=0.6, color='#cccccc')
    plt.tight_layout()

    plt.show()


def plot_matches(ax, image1, image2, keypoints1, keypoints2, matches,
                 keypoints_color='r', matches_color=None, plot_matche_points=True, matchline=True, matchlinewidth=0.5,
                 alignment='horizontal'):
    """Plot matched features.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matches and image are drawn in this ax.
    image1 : (N, M [, 3]) array
        First grayscale or color image.
    image2 : (N, M [, 3]) array
        Second grayscale or color image.
    keypoints1 : (K1, 2) array
        First keypoint coordinates as ``(row, col)``.
    keypoints2 : (K2, 2) array
        Second keypoint coordinates as ``(row, col)``.
    matches : (Q, 2) array
        Indices of corresponding matches in first and second set of
        descriptors, where ``matches[:, 0]`` denote the indices in the first
        and ``matches[:, 1]`` the indices in the second set of descriptors.
    keypoints_color : matplotlib color, optional
        Color for keypoint locations.
    matches_color : matplotlib color, optional
        Color for lines which connect keypoint matches. By default the
        color is chosen randomly.
    only_matches : bool, optional
        Whether to only plot matches and not plot the keypoint locations.
    alignment : {'horizontal', 'vertical'}, optional
        Whether to show images side by side, ``'horizontal'``, or one above
        the other, ``'vertical'``.

    """

    # image1 = img_as_float(image1)
    # image2 = img_as_float(image2)

    new_shape1 = list(image1.shape)
    new_shape2 = list(image2.shape)

    if image1.shape[0] < image2.shape[0]:
        new_shape1[0] = image2.shape[0]
    elif image1.shape[0] > image2.shape[0]:
        new_shape2[0] = image1.shape[0]

    if image1.shape[1] < image2.shape[1]:
        new_shape1[1] = image2.shape[1]
    elif image1.shape[1] > image2.shape[1]:
        new_shape2[1] = image1.shape[1]

    if new_shape1 != image1.shape:
        # new_image1 = np.zeros(new_shape1, dtype=image1.dtype)
        new_image1 = np.full(new_shape1, 255)
        new_image1[:image1.shape[0], :image1.shape[1]] = image1
        image1 = new_image1

    if new_shape2 != image2.shape:
        # new_image2 = np.zeros(new_shape2, dtype=image2.dtype)
        new_image2 = np.full(new_shape2, 255)
        new_image2[:image2.shape[0], :image2.shape[1]] = image2
        image2 = new_image2

    offset = np.array(image1.shape)
    if alignment == 'horizontal':
        if image2.ndim == 3:
            blank = np.full((new_shape2[0], 10, 3), 255)
        if image1.ndim == 2 or image2.ndim == 2:
            blank = np.full((new_shape2[0], 10), 255)
        image = np.concatenate([image1, blank, image2], axis=1)
        offset[0] = 0
        offset[1] += 10
    elif alignment == 'vertical':
        if image2.ndim == 3:
            blank = np.full(10, (new_shape2[1], 3), 255)
        if image1.ndim == 2:
            blank = np.full(10, (new_shape2[1]), 255)
        image = np.concatenate([image1, blank, image2], axis=0)
        offset[1] = 0
        offset[0] += 10
    else:
        mesg = ("plot_matches accepts either 'horizontal' or 'vertical' for "
                "alignment, but '{}' was given. See "
                "https://scikit-image.org/docs/dev/api/skimage.feature.html#skimage.feature.plot_matches "  # noqa
                "for details.").format(alignment)
        raise ValueError(mesg)

    if plot_matche_points:
        ax.scatter(keypoints1[:, 0], keypoints1[:, 1],
                   facecolors='none', edgecolors=keypoints_color, marker='.')
        ax.scatter(keypoints2[:, 0] + offset[1], keypoints2[:, 1] + offset[0],
                   facecolors='none', edgecolors=keypoints_color, marker='.')

    ax.imshow(image, interpolation='nearest', cmap='gray')
    ax.axis((0, image1.shape[1] + offset[1], image1.shape[0] + offset[0], 0))

    if matchline == True:
        for i in range(matches.shape[0]):
            idx1 = matches[i, 0]
            idx2 = matches[i, 1]

            if matches_color is None:
                color = np.random.rand(3)
            else:
                color = matches_color

            ax.plot((keypoints1[idx1, 0], keypoints2[idx2, 0] + offset[1]),
                    (keypoints1[idx1, 1], keypoints2[idx2, 1] + offset[0]),
                    '-', color=color, linewidth=matchlinewidth, marker='+', markersize=4)
