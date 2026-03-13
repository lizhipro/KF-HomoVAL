from datetime import datetime
import os
import numpy as np
import matplotlib.pyplot as plt
from utils.plot_utils import plot_kf_homo_traj, plot_kf_homo_err


def save_results(poses, data_config, start_idx, i, show_only=False):
    if not show_only:
        res_dir = os.path.join(
            data_config["dir"], datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
        if not os.path.exists(res_dir):
            os.makedirs(res_dir)

    fig, ax = plt.subplots(figsize=(9, 7))
    plot_kf_homo_traj(ax, positions=poses, data_config=data_config)
    if not show_only:
        plt.savefig(os.path.join(
            res_dir, data_config["name"] + "-s%d~e%d-traj.svg" % (start_idx, i)), dpi=400)

    fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    plot_kf_homo_err(axs, positions=poses, data_config=data_config)

    if not show_only:
        plt.savefig(os.path.join(
            res_dir, data_config["name"] + "-s%d~e%d-err.svg" % (start_idx, i)), dpi=400)
        np.savez(os.path.join(
            res_dir, data_config["name"] + "-s%d~e%d-err.npz" % (start_idx, i)), **poses)
