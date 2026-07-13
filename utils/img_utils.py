import numpy as np
import glob
from PIL import Image
import torch
from torchvision import models, transforms
from math import ceil
import os
import cv2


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


def load_uav_img(data_config):
    image_dir, ext = data_config["image_dir"], data_config["image_ext"]
    image_list = sorted(glob.glob(image_dir + ext))
    gps_list = []
    ts_list = []
    for i, img_fname in enumerate(image_list):
        basename = os.path.basename(img_fname)
        if "@" in basename:
            gps_list.append([float(basename.split("@")[2]),
                            float(basename.split("@")[3])])
            ts_list.append(float(basename.split("@")[1])*1e-3)
        else:
            gps_list.append([0, 0])
            ts_list.append(0)

    return image_list, gps_list, ts_list


def load_I_name_from_file(image_dir, file_name, ext):
    image_list = []
    GPS_list = []
    ts_list = []
    with open(os.path.join(image_dir, file_name), "r") as f:
        lines = f.readlines()
        for line in lines:
            frame_info = line.strip().split(" ")
            image_list.append(os.path.join(image_dir, frame_info[0]+ext))
            GPS_list.append([float(frame_info[1]), float(frame_info[2])])
            # DJI_20240918_01.jpg -> 123456
            ts_list.append(int(frame_info[0].split("_")[-1]))

    return image_list, GPS_list, ts_list


def img2tensor(img_name, opt_img_height, opt_img_width):
    curr_img = cv2.imread(img_name)
    curr_img = cv2.cvtColor(curr_img, cv2.COLOR_RGB2BGR)
    w, h = curr_img.shape[1], curr_img.shape[0]

    scaled = min(h/opt_img_height, w/opt_img_width)

    # 取较小的作为边长
    w_side = int(scaled * opt_img_width)
    h_side = int(scaled * opt_img_height)
    cx, cy = w // 2, h // 2
    # 计算裁剪区域 (左, 上, 右, 下)
    left = cx - w_side // 2
    upper = cy - h_side // 2
    right = cx + w_side // 2
    lower = cy + h_side // 2
    # 裁剪
    cropped_img = curr_img[upper:lower, left:right]
    curr_img_rz = cv2.resize(
        cropped_img, (opt_img_width, opt_img_height))

    I = np.zeros((1, 3, opt_img_height, opt_img_width), dtype=np.uint8)
    I[0, :, :, :] = np.array(curr_img_rz).transpose(2, 0, 1)

    return I


def load_map(map_loc):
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
