import matplotlib
from utils.kf_inv_vo import EKFHomoVAL
from utils import img_utils
from utils import motion_utils
from utils.plot_utils import *
import os
import sys
from datetime import datetime
import json5

import torch
from torchvision import models, transforms
from PIL import Image, ImageDraw
from torch.autograd import Variable
import math
import autograd.numpy as np
from autograd import grad, jacobian
import matplotlib.pyplot as plt
import scipy.io as sio
import warnings
from types import SimpleNamespace
import pandas as pd

import DeepLKBatch as dlk
from ihn.network import IHN
from ihn.eval import ihn_evaluate

matplotlib.use('TkAgg')


def generate_uav_image(data_config):
    N = data_config["N"]                     # 点数
    t = np.linspace(0, 500, N)   # 时间序列 (s)
    deg2rad = np.pi / 180

    # 姿态角范围
    roll_max = 10 * deg2rad     # 最大横滚角
    pitch_max = 10 * deg2rad    # 最大俯仰角

    phi = np.linspace(-roll_max, roll_max, N)
    theta = np.ones(N) * np.pi/36

    # 偏航角缓慢变化（比如匀速转弯）
    psi = data_config["init_angle"] * deg2rad + 0.00314 * t   # rad, 缓慢变化

    # 位置轨迹 (圆周 + 缓慢爬升)
    init_x = (data_config["init_x"] - data_config["map_width"] // 2) * \
        data_config['map_resolution']
    init_y = (data_config["init_y"] - data_config["map_height"] // 2) * \
        data_config['map_resolution']
    init_z = data_config["init_z"]
    radius = 350
    x = radius * np.cos(np.pi * 2 / 500 * t) + init_x - radius
    y = radius * np.sin(np.pi * 2 / 500 * t) + init_y
    z = init_z + 0.04 * t   # 缓慢上升

    eulers = np.array([phi, theta, psi]).transpose()
    trans = np.array([x, y, z]).transpose()

    return eulers, trans


def uavloc_simu_kf_inv(data_config, enabled_plot=True, start_idx=0):
    # 机载图像序列
    img_h, img_w = data_config["opt_img_height"], data_config["opt_img_width"]
    # 卫星地图
    M = img_utils.load_map(data_config["map_loc"])
    map_h, map_w, _ = M.shape

    # DLK init
    # ihn_args = SimpleNamespace(**data_config["ihn"])
    # ihn_model = IHN(ihn_args)
    # model_med = torch.load(ihn_args.model, map_location='cuda:0')
    # ihn_model.load_state_dict(model_med['net'])
    # device = torch.device('cuda:' + str(ihn_args.gpuid[0]))
    # ihn_model.to(device)
    # ihn_model.eval()

    dlk_net = dlk.DeepLK(dlk.custom_net(
        data_config["dlk"]["model_path"]))

    last_diff_score = 10.0
    fu = data_config["fu"]
    fv = data_config["fv"]

    psi = math.radians(data_config["init_angle"])

    # P_s = R @ P_u + t, t 是uav在卫星相机坐标系下的位置
    t = np.array([
        [(data_config["init_x"] - map_w // 2) * data_config['map_resolution']],
        [(data_config["init_y"] - map_h // 2) * data_config['map_resolution']],
        [data_config['init_z']]
    ])

    init_state = np.array(
        [[t[0, 0], t[1, 0], 0, 0, t[2, 0], 0, 0, psi]]).transpose()
    kf = EKFHomoVAL(init_state, data_config)

    start_idx = data_config["start_idx"]
    eulers, trans = generate_uav_image(data_config)

    positions_opt = np.array([[data_config["init_x"], data_config["init_y"]]])
    positions_opt_p = np.array(
        [[data_config["init_x"], data_config["init_y"]]])
    positions_gt = np.array([[data_config["init_x"], data_config["init_y"]]])

    states = np.array([[*init_state.reshape(-1), *trans[0], *eulers[0]]])

    # 画图
    fig, axs_warp = plt.subplots(1, 3, figsize=(9, 3))

    for i in range(start_idx+1, len(trans)):
        gt_state = np.array([trans[i][0], trans[i][1], 0.0,
                            0.0, trans[i][2], *eulers[i]])
        gt_homo = kf.get_homo_with_pers(gt_state)
        gt_p = motion_utils.H_to_p(gt_homo)
        I = motion_utils.warp_map(M.astype(np.float32), gt_p, (128, 128))
        T_tens = Variable(torch.from_numpy(I).float())

        # template 和 map 之间的 motion
        # curr_P_init = compute_Pmk(curr_P_init, curr_P, T)

        # 模拟一次预测
        kf.predict()
        curr_H = kf.get_homo(kf.state)
        curr_p_init = motion_utils.H_to_p(curr_H)

        if i % 1 == 0:
            p_mk = curr_p_init
            # 提取template的特征，记为 `T_tens`
            print("======= match template to map =======")
            for idx in range(3):
                # Warp the satellite map
                M_tmpl = motion_utils.warp_map(
                    M.astype(np.float32), p_mk, (img_h, img_w))
                if idx == 0:
                    M_tmpl_ori = M_tmpl
                M_tmpl_tens = Variable(torch.from_numpy(M_tmpl).float())

                # ============ CLKN alignment ============
                M_tmpl_tens_nmlz = dlk.normalize_img_batch(M_tmpl_tens)
                T_tens_nmlz = dlk.normalize_img_batch(T_tens)

                p_lk, _, itr_dlk = dlk_net(
                    M_tmpl_tens_nmlz, T_tens_nmlz, tol=2e-5, max_itr=data_config["dlk"]["max_itr_dlk"], conv_flag=1, ret_itr=True)
                # 计算patch与实时图之间的差距
                p_lk = p_lk.data.numpy()

                # ============ IHN alignment ============
                # p_lk = ihn_evaluate(None, ihn_model,
                #                     M_tmpl_tens, T_tens, ihn_args)
                # p_lk = rhwf_evaluate(axs_ihn, rhwf_model,
                #                      M_tmpl_tens, T_tens, rhwf_args)

                diff_score = np.linalg.norm(p_lk.reshape(-1))

                if idx >= 1 and last_diff_score < diff_score:
                    print("iteration break at itr-%d: last_diff_score=%.3f, diff_score=%.3f" % (
                        idx, last_diff_score, diff_score))
                    last_diff_score = diff_score
                    break
                last_diff_score = diff_score

                print("Differences of the map patch and template: ", diff_score)

                H_rel = motion_utils.p_to_H(p_lk)
                H_org = motion_utils.p_to_H(p_mk)
                H_opt = H_org @ H_rel
                H_opt = H_opt / H_opt[:, -1, -1]

                p_mk = motion_utils.H_to_p(H_opt)

            H_obs = motion_utils.p_to_H(p_mk)[0]

            # 更新
            # kf.update(
            #     H_obs.reshape(-1)[:-1], np.diag([4e-8, 4e-8, 1, 4e-8, 4e-8, 1, 0.01, 0.01]))
            R11 = 0.1 * (curr_H[0, 0] ** 2) + 2.0
            R12 = 0.1 * (curr_H[0, 1] ** 2) + 2.0
            kf.update(
                H_obs.reshape(-1, 1)[:-1], np.diag([R11, R12, 36, R12, R11, 36, 1e-6, 1e-6]))

            # 定位过程结束，以下部分是画图部分的内容
            if i > 500:
                M_tmpl_w = motion_utils.warp_map(
                    M.astype(np.float32), p_mk, (img_h, img_w))
                plot_warp(axs_warp, i, M_tmpl_ori.astype(np.uint8),
                          M_tmpl_w.astype(np.uint8), I.astype(np.uint8)[0])
                plt.show(block=False)
            print("======= end matched =======")

        pos_opt_p = kf.get_pos() / \
            data_config["map_resolution"] + np.array([map_w // 2, map_h // 2])
        curr_H = kf.get_homo(kf.state)
        pos_opt = np.array([curr_H[0, -1] + map_w // 2,
                            curr_H[1, -1] + map_h // 2])
        positions_opt = np.append(positions_opt, [pos_opt], axis=0)
        positions_opt_p = np.append(positions_opt_p, [pos_opt_p], axis=0)

        states = np.append(
            states, [[*kf.state.reshape(-1), *trans[i], *eulers[i]]], axis=0)

        print("\n======= current frame %d =======" % (i))
        print("Estimated location: (%.3f, %.3f)" %
              (pos_opt_p[0], pos_opt_p[1]))
        pos_gt = trans[i, :-1] / \
            data_config["map_resolution"] + np.array([map_w // 2, map_h // 2])
        positions_gt = np.append(positions_gt, [pos_gt], axis=0)
        print("Ground truth: (%.3f, %.3f)" %
              (pos_gt[0], pos_gt[1]))
        distance_error_curr = data_config["map_resolution"] * \
            np.linalg.norm(pos_opt_p - pos_gt)
        print("Error of estimated location: %.3fm" % distance_error_curr)

    plt.figure(figsize=(8, 5))
    plt.imshow(transforms.ToPILImage()(torch.from_numpy(M.transpose(2, 0, 1))))
    plt.plot(positions_opt[:, 0], positions_opt[:, 1],
             's-', markevery=10, linewidth=2.0)
    plt.plot(positions_opt_p[:, 0], positions_opt_p[:, 1],
             's-', markevery=10, linewidth=2.0)
    plt.plot(positions_gt[:, 0], positions_gt[:, 1],
             's-', markevery=10, color="black", linewidth=2.0)
    plt.title(data_config["name"]+': Trajectory')
    plt.legend(['HomographyKF', 'HomographyKF-p', 'Ground truth'])
    plt.xlim(0, map_w)
    plt.ylim(map_h, 0)
    plt.tight_layout()
    plt.savefig(os.path.join(
        data_config["dir"], data_config["name"] + "-s%d~e%d-traj.png" % (start_idx, i)), dpi=400)
    plt.show()

    plt.figure(figsize=(8, 5))
    err_2d = (positions_gt-positions_opt)*data_config["map_resolution"]
    total_dist = motion_utils.calc_distance(
        positions_gt) * data_config["map_resolution"]
    err_2d_rms = np.linalg.norm(err_2d, axis=1)
    plt.plot(err_2d_rms, 'o-', color='black')
    plt.plot(err_2d, 'o-')
    plt.xlabel("UAV image index")
    plt.ylabel("error (m)")
    plt.legend(["2D", " X", " Y"])
    plt.ylim([-50, 50])
    plt.title(
        data_config["name"]+': 2D position error (RMS) %.3fm/%.3fm' % (np.mean(err_2d_rms[err_2d_rms < 50]), total_dist))
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(
        data_config["dir"], data_config["name"] + "-s%d~e%d-err.png" % (start_idx, i)), dpi=400)
    plt.show()

    np.savez(os.path.join(data_config["dir"], "result-" +
                          data_config["name"] + "-s%d~e%d-err.npz" % (start_idx, i)), positions_opt=positions_opt, positions_opt_p=positions_opt_p, positions_gt=positions_gt)
    cols = ['x-est', 'y-est', 'dx-est', 'dy-est', 'z-est', 'phi-est',
            'theta-est', 'psi-est', 'x', 'y', 'z', 'phi', 'theta', 'psi']
    df = pd.DataFrame(data=states, columns=cols)
    df.to_csv(os.path.join(data_config["dir"], data_config["name"] + "-s%d~e%d-err.csv" %
              (start_idx, i)), index=None)


def homography_update(I, M, model, ekf: EKFHomoVAL, H_mk, iters, data_config):
    T_np = np.expand_dims(I[0, :, :, :], axis=0)
    T_tens = Variable(torch.from_numpy(T_np).float())
    last_diff_score = 10.0

    # Warp the satellite map
    M_tmpl = motion_utils.warp_map(M.astype(
        np.float32), H_mk, (data_config['opt_img_height'], data_config['opt_img_width']))
    M_tmpl_tens = Variable(torch.from_numpy(M_tmpl).float())
    M_tmpl_ori = M_tmpl

    for idx in range(iters):
        # ============ CLKN alignment ============
        if data_config["mode"] == "dlk":
            M_tmpl_tens_nmlz = dlk.normalize_img_batch(M_tmpl_tens)
            T_tens_nmlz = dlk.normalize_img_batch(T_tens)

            p_lk, _, itr_dlk = model(
                M_tmpl_tens_nmlz, T_tens_nmlz, tol=2e-5, max_itr=data_config["dlk"]["max_itr_dlk"], conv_flag=1, ret_itr=True)
            # 计算patch与实时图之间的差距
            p_lk = p_lk.cpu().data.numpy()

        # ============ IHN alignment ============
        if data_config["mode"] == "ihn":
            p_lk = ihn_evaluate(None, model,
                                M_tmpl_tens, T_tens, data_config['ihn'])
            # p_lk = rhwf_evaluate(axs_ihn, rhwf_model,
            #                      M_tmpl_tens, T_tens, rhwf_args)

        diff_score = np.linalg.norm(p_lk.reshape(-1))

        if idx >= 1 and last_diff_score < diff_score:
            print("iteration break at itr-%d: last_diff_score=%.3f, diff_score=%.3f" % (
                idx, last_diff_score, diff_score))
            last_diff_score = diff_score
            break
        last_diff_score = diff_score

        # print("Differences of the map patch and template: %.3f" % diff_score)

        H_rel = motion_utils.p_to_H(p_lk)[0]
        H_opt = H_mk @ H_rel
        H_mk = H_opt / H_opt[-1, -1]

        M_tmpl = motion_utils.warp_map(M.astype(
            np.float32), H_mk, (data_config['opt_img_height'], data_config['opt_img_width']))
        M_tmpl_tens = Variable(torch.from_numpy(M_tmpl).float())

    # Homography观测更新
    corners = H_mk @ ekf.corners

    residual_corners = ekf.update(corners.reshape(12, 1))

    return H_mk, M_tmpl_ori, M_tmpl


def init_homo_model(data_config):
    # DLK init
    device = "cuda" if torch.cuda.is_available() else 'cpu'
    model = None

    if data_config["mode"] == "ihn":
        ihn_args = SimpleNamespace(**data_config["ihn"])
        model = IHN(ihn_args)
        model_med = torch.load(ihn_args.model, map_location='cuda:0')
        model.load_state_dict(
            model_med['net'] if 'net' in model_med else model_med)
        model.to(device)
        model.eval()

    if data_config["mode"] == "dlk":
        model = dlk.DeepLK(dlk.custom_net(data_config["dlk"]["model_path"]))

    return model


def init_homo_kf(data_config):
    psi = math.radians(data_config["init_angle"])

    # P_s = R @ P_u + t, t 是uav在卫星相机坐标系下的位置
    t = np.array([
        [(data_config["init_x"] - data_config['map_width'] // 2)
         * data_config['map_resolution']],
        [(data_config["init_y"] - data_config['map_height'] // 2)
         * data_config['map_resolution']],
        [1 - data_config["init_z"]]
    ])

    init_state = np.array(
        [[t[0, 0], t[1, 0], 0, 0, t[2, 0], 0, 0, psi, 0.004]]).transpose()
    kf_homo = EKFHomoVAL(init_state, data_config)

    return kf_homo, init_state


def init_cam_param(data_config, opt_img_height, opt_img_width):
    # init camera param
    h, w = data_config['img_height'], data_config['img_width']
    scaled = min(h/opt_img_height, w/opt_img_width)

    data_config["fu"] = data_config["fu"] / scaled
    data_config["fv"] = data_config["fv"] / scaled
    data_config["cu"] = data_config["cu"] / scaled \
        - (w/scaled-opt_img_width) / 2

    data_config["cv"] = data_config["cv"] / scaled \
        - (h/scaled-opt_img_height) / 2

    data_config['opt_img_height'] = opt_img_height
    data_config['opt_img_width'] = opt_img_width

    return scaled


def uavloc_kf_inv_vo(data_config, opt_img_h, opt_img_w, enabled_plot=True):
    # 机载图像序列
    img_list, gps_list, ts_list = img_utils.load_uav_img(data_config)

    # for changping dataset
    # img_list, gps_list, ts_list = img_utils.load_I_name_from_file(
    #     data_config['image_dir'], "poses.txt", data_config['image_ext'])

    # 卫星地图
    ref_map = img_utils.load_map(data_config["map_loc"])
    map_h, map_w, _ = ref_map.shape

    # VO 估计
    incre_poses, vo_idx = [], 0
    if data_config["enabled_vo_obs"] and "pose_file" in data_config:
        vo_data = np.loadtxt(data_config["pose_file"])
        incre_poses = motion_utils.get_incremental_pose(vo_data)

    init_cam_param(data_config, opt_img_h, opt_img_w)
    model = init_homo_model(data_config)
    kf_homo, init_state = init_homo_kf(data_config)

    poses_sim = np.array([[data_config["init_x"], data_config["init_y"]]])
    poses_homo = np.array(
        [[data_config["init_x"], data_config["init_y"]]])
    poses_gt = np.array([[data_config["init_x"], data_config["init_y"]]])
    states = np.array(
        [[*init_state.reshape(-1), data_config["init_x"], data_config["init_y"]]])
    # residuals = np.array([np.zeros(12)])

    # 画图
    fig_warp, axs_warp = plt.subplots(1, 4, figsize=(13, 3))
    # fig, axs_ihn = plt.subplots(1, 3, figsize=(10, 3))
    res_dir = os.path.join(
        data_config["dir"], data_config['mode']+"-"+datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
    if not os.path.exists(res_dir + "/visualize"):
        os.makedirs(res_dir + "/visualize")

    start_idx = data_config["start_idx"]
    for i in range(start_idx+1, len(img_list)):
        img_uav_ten = img_utils.img2tensor(img_list[i], opt_img_h, opt_img_w)

        # template 和 map 之间的 motion
        # curr_P_init = compute_Pmk(curr_P_init, curr_P, T)

        print("\n======= current frame %d =======" % (i))

        # 模拟一次预测
        vo_obs = None
        if data_config["enabled_vo_obs"]:
            while vo_idx < len(incre_poses) and ts_list[i] > incre_poses[vo_idx][0] + 0.01:
                vo_idx += 1
            if vo_idx < len(incre_poses) and abs(ts_list[i] - incre_poses[vo_idx][0]) < 0.01:
                # kf.update_vo(vo_obs, np.diag(
                #     [6e-6, 6e-6, 6e-4, 1e-4, 1e-4, 1e-4]))
                vo_obs = np.array(incre_poses[vo_idx])

        kf_homo.predict(vo_pose=vo_obs)

        if data_config["enabled_homo_obs"]:
            curr_H = kf_homo.get_homo(kf_homo.state)
            H_mk = curr_H

            H_mk, img_ref_ten, warp_ref_ten = homography_update(
                img_uav_ten, ref_map, model, kf_homo, H_mk, 3, data_config)

        pose_homo = kf_homo.get_pos() / \
            data_config["map_resolution"] + np.array([map_w // 2, map_h // 2])
        curr_H = kf_homo.get_homo(kf_homo.state)
        pose_sim = np.array([curr_H[0, -1] + map_w // 2,
                            curr_H[1, -1] + map_h // 2])
        poses_sim = np.append(poses_sim, [pose_sim], axis=0)
        poses_homo = np.append(poses_homo, [pose_homo], axis=0)
        pose_gt = motion_utils.lag_log_to_pix_pos(
            ref_map, gps_list[i], data_config["Map_GPS_1"], data_config["Map_GPS_2"])
        poses_gt = np.append(poses_gt, [pose_gt], axis=0)
        states = np.append(
            states, [[*kf_homo.state.reshape(-1), *pose_gt]], axis=0)
        # residuals = np.append(residuals, [residual_corners], axis=0)

        print("Estimated location: (%.3f, %.3f)" %
              (pose_homo[0], pose_homo[1]))
        print("Ground truth: (%.3f, %.3f)" %
              (pose_gt[0], pose_gt[1]))
        distance_error_curr = data_config["map_resolution"] * \
            np.linalg.norm(pose_homo - pose_gt)
        print("Error of estimated location: %.3fm" % distance_error_curr)

        # 定位过程结束，以下部分是画图部分的内容
        if distance_error_curr > 30 or i % 20 == 0:
            curr_H_pers = kf_homo.get_homo_with_pers(kf_homo.state)
            img_ref_updated = motion_utils.warp_map(ref_map.astype(np.float32),
                                                    curr_H_pers, (opt_img_h, opt_img_w))

            plot_warp(axs_warp, i, img_ref_ten.astype(np.uint8),
                      warp_ref_ten.astype(np.uint8), img_uav_ten.astype(np.uint8)[0], img_ref_updated.astype(np.uint8))
            save_path = os.path.join(
                res_dir, 'visualize', f'align_{i}.png')
            fig_warp.savefig(save_path, dpi=70, bbox_inches='tight')
        # print("======= end matched =======")

        if distance_error_curr > 50:
            break

    # save results
    poses = {
        "positions_gt": poses_gt,
        'positions_dlk' if data_config["mode"] == 'dlk' else 'positions_homo': poses_homo,
        'positions_sim': poses_sim
    }

    fig, ax = plt.subplots(figsize=(9, 7))
    plot_kf_homo_traj(ax, positions=poses, data_config=data_config)
    plt.savefig(os.path.join(
        res_dir, data_config["name"] + "-s%d~e%d-traj.svg" % (start_idx, i)), dpi=400)

    fig, axs = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    plot_kf_homo_err(axs, positions=poses, data_config=data_config)
    plt.savefig(os.path.join(
        res_dir, data_config["name"] + "-s%d~e%d-err.svg" % (start_idx, i)), dpi=400)

    np.savez(os.path.join(res_dir, data_config["name"] + "-s%d~e%d-err.npz" % (start_idx, i)),
             poses)
    cols = ['x-est', 'y-est', 'dx-est', 'dy-est', 'z-est',
            'phi-est', 'theta-est', 'psi-est', 'f', 'x', 'y']
    df = pd.DataFrame(data=states, columns=cols)
    df.to_csv(os.path.join(res_dir, data_config["name"] + "-s%d~e%d-err.csv" %
              (start_idx, i)), index=None)


def main_aerialVL():

    seqs = [
        "aerialVL/LT01/configLT-01.jsonc",
    ]

    for seq in seqs:
        f_dataset = open(seq)
        data_config = json5.load(f_dataset)
        # data_config['mode'] = 'ihn'
        # uavloc_kf_inv_vo(data_config, opt_img_h=128, opt_img_w=128)
        data_config['mode'] = 'dlk'
        uavloc_kf_inv_vo(data_config, opt_img_h=128, opt_img_w=128)
        f_dataset.close()

    print("--- end ---")


if __name__ == "__main__":
    # main()
    warnings.filterwarnings("ignore")
    plt.rcParams['font.family'] = 'Microsoft YaHei'
    plt.rcParams['axes.unicode_minus'] = False

    # main()
    main_aerialVL()
