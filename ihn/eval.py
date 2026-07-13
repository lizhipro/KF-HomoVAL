import numpy as np
import cv2
import matplotlib.pyplot as plt
import torchvision

from ihn.network import IHN
from utils.motion_utils import H_to_p


def ihn_evaluate(axs, model: IHN, img1, img2, args):
    img1 = img1.to(model.device)
    img2 = img2.to(model.device)
    four_pred = model(img1, img2, iters_lev0=args['iters_lev0'],
                      iters_lev1=args['iters_lev1'], test_mode=True)
    deltaD_est = four_pred[0].cpu().detach().numpy()
    deltaD_est = np.array([
        deltaD_est[:, 0, 0],
        deltaD_est[:, 1, 0],
        deltaD_est[:, 1, 1],
        deltaD_est[:, 0, 1],
    ], dtype=np.float32)

    # D4_ori = np.array([
    #     [0.0, 0.0],
    #     [0.0, img1.shape[-1]],
    #     [img1.shape[-2], img1.shape[-1]],
    #     [img1.shape[-2], 0]
    # ], dtype=np.float32)

    D4_ori = np.array([
        [-img1.shape[-1]//2, -img1.shape[-1]//2],
        [-img1.shape[-1]//2, img1.shape[-1]//2],
        [img1.shape[-2] // 2, img1.shape[-1] // 2],
        [img1.shape[-2]//2, -img1.shape[-1]//2]
    ], dtype=np.float32)

    D4_homo_est = D4_ori + deltaD_est

    H_est = cv2.getPerspectiveTransform(D4_ori, D4_homo_est)

    if axs is not None:
        img1 = torchvision.utils.make_grid((img1)).cpu().int().numpy()
        img1 = np.transpose(img1, (1, 2, 0))
        img1 = img1.astype(np.uint8)
        img2 = torchvision.utils.make_grid((img2)).cpu().int().numpy()
        img2 = np.transpose(img2, (1, 2, 0))
        img2 = img2.astype(np.uint8)

        warped_image_est = cv2.warpPerspective(
            img1, H_est, (img1.shape[1], img1.shape[0]))

        axs[0].imshow(img1)
        axs[0].set_title("warped_image")
        axs[1].imshow(warped_image_est)
        axs[1].set_title("unwarped_image_est")
        axs[2].imshow(img2)
        axs[2].set_title("ori_image")

        plt.tight_layout()
        plt.show(block=False)

    return H_to_p(np.linalg.inv(H_est))
