import numpy as np
import glob
from PIL import Image
import torch
from torchvision import models, transforms
from math import ceil
import os


def load_I(image_dir, ext, scaled_im_height):

    image_list = sorted(glob.glob(image_dir + ext))

    sample_img = Image.open(image_list[0])
    w1, h1 = sample_img.size
    aspect = w1 / h1
    scaled_im_width = round(aspect * scaled_im_height)
    I = np.zeros((len(image_list), 3, scaled_im_height, scaled_im_width))
    ten_perc = ceil(len(image_list)/10)
    print("loading I ...")

    GPS_list = []

    for i, img_fname in enumerate(image_list):
        basename = os.path.basename(img_fname)
        GPS_list.append([float(basename.split("@")[2]),
                        float(basename.split("@")[3])])

        curr_img = Image.open(img_fname)
        curr_img_rz = curr_img.resize((scaled_im_width, scaled_im_height))
        curr_img_rz_tens = transforms.ToTensor()(curr_img_rz)
        I[i, :, :, :] = curr_img_rz_tens.numpy()

        if (i % ten_perc == 0):
            print("... {:.2%} ...".format(i/len(image_list)))

    return I, GPS_list


def load_I_name(image_dir, ext):
    image_list = sorted(glob.glob(image_dir + ext))
    GPS_list = []
    ts_list = []
    for i, img_fname in enumerate(image_list):
        basename = os.path.basename(img_fname)
        GPS_list.append([float(basename.split("@")[2]),
                        float(basename.split("@")[3])])
        ts_list.append(float(basename.split("@")[1])*1e-3)

    return image_list, GPS_list, ts_list


def img2tensor(img_name, scaled_im_height, scaled_im_width):
    curr_img = Image.open(img_name)
    w, h = curr_img.size
    # 取较小的作为边长
    side = min(w, h)
    cx, cy = w // 2, h // 2
    # 计算裁剪区域 (左, 上, 右, 下)
    left = cx - side // 2
    upper = cy - side // 2
    right = cx + side // 2
    lower = cy + side // 2
    # 裁剪
    cropped_img = curr_img.crop((left, upper, right, lower))

    curr_img_rz = cropped_img.resize((scaled_im_width, scaled_im_height))
    # img1 = torch.from_numpy(np.array(curr_img_rz)).float().permute(2, 0, 1)
    # curr_img_rz_tens = transforms.ToTensor()(curr_img_rz)
    I = np.zeros((1, 3, scaled_im_height, scaled_im_width))
    I[0, :, :, :] = np.array(curr_img_rz).transpose(2, 0, 1)

    return I


def load_M(map_loc):
    M_pil = Image.open(map_loc)

    # M_tens = transforms.ToTensor()(M_pil)

    # M = M_tens.numpy()
    # return M

    return np.array(M_pil)


def plt_axis_match_tens(tens):
    np_img = tens.numpy()
    temp = np.swapaxes(np_img, 0, 2)
    temp = np.swapaxes(temp, 0, 1)
    return temp


def plt_axis_match_np(np_img):
    temp = np.swapaxes(np_img, 0, 2)
    temp = np.swapaxes(temp, 0, 1)
    return temp


if __name__ == "__main__":
    import json5

    f_dataset = open("aerialVL/configLT-02.jsonc")
    # f_dataset = open("Village/config.jsonc")
    data_config = json5.load(f_dataset)
    f_dataset.close()

    imgs_dir = "/mnt/d/Pride/低空经济/视觉定位/数据集/aerialVL/VPR/map_database/level1"
    image_list, GPS_list, ts_list = load_I_name(
        imgs_dir, ext=data_config['image_ext'])
    np.savetxt(os.path.join(
        data_config["dir"], "gps.txt"), GPS_list, fmt="%s")

    if not os.path.exists(os.path.join(data_config["image_dir"], "config")):
        os.makedirs(os.path.join(data_config["image_dir"], "config"))

    image_list = [os.path.basename(name)[:-4] for name in image_list]
    np.savetxt(os.path.join(
        data_config["image_dir"], "config/timestamp.txt"), image_list, fmt="%s")
