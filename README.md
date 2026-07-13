# Robust 6-DoF Absolute Visual Localization for UAVs via Deep Homography Estimation

> **The software and documentation will be completed after the paper is accepted.**

## Introduction

Accurate absolute localization is essential to Unmanned Aerial Vehicles (UAVs) operating in low-altitude environments. Global Navigation Satellite System (GNSS) signals are weak and susceptible to interference, making them unreliable in the case of absolute positioning. Absolute Visual Localization (AVL), which matches onboard images with geo-referenced satellite maps, provides a viable alternative in GNSS-denied scenarios.  However, many existing approaches rely on an assumption of similarity transformation between images to be aligned, which is often violated by non-zero horizontal angles in practice,  leading to localization bias and fragility to appearance variations. This paper proposes a visual alignment localization method that estimates the full homography between UAV and satellite images and fuses it with incremental motion observations. By jointly estimating orientation and position, the proposed method substantially reduces localization bias and improves robustness. Experimental results on real-world datasets demonstrate that our method achieves an average localization error reduction of approximately 60% for UAV flight sequences with non-zero horizontal attitude angles.

## Absolute Visual Localization Pipline

<img src="fig/pipline.png" alt="示意图" width="540">


## Get-Started

### 1. Dependences install

```shell
pip install -r requirements.txt
```

### 2. AerialVL Dataset prepare
- Save the estimations of ORB-SLAM3 in `TUM` format, for an example:
```
1679113317.349000 0.013157481 0.029055715 -0.004582818 -0.008868817 -0.007217564 0.000870557 0.999934256
1679113317.849000 0.026967993 0.058416989 -0.009700380 -0.005512494 -0.014672980 -0.004596713 0.999866605
1679113318.349000 0.039939515 0.086948134 -0.014075407 -0.013547689 -0.011411372 -0.004122285 0.999834657
```
- Compute the satellite-map pixel coordinates and the UAV heading from the initial state

### 3. Check and modify the configure file: `aerialVL/configLT-01.jsonc`
| **Category**               | **Fields**                                                                                                                                                     | **Description**                                                                                                                                                         |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Experiment**             | `name`, `dir`, `mode`                                                                                                                                          | Experiment name, sequence directory, and localization backend (`ihn` or `dlk`).                                                                                         |
| **Image Input**            | `image_dir`, `image_ext`, `start_idx`                                                                                                                          | Path to the UAV image sequence, image format, and starting frame index.                                                                                                 |
| **Localization Models**    | `dlk.model_path`, `dlk.max_itr_dlk`, `ihn.model`, `ihn.lev0`, `ihn.lev1`, `ihn.iters_lev0`, `ihn.iters_lev1`, `ihn.gpuid`, `ihn.weight`, `ihn.mixed_precision` | Configuration of the DLK and IHN models, including checkpoints, optimization iterations, pyramid levels, and inference settings.                                        |
| **Satellite Map**          | `map_loc`, `Map_GPS_1`, `Map_GPS_2`, `map_width`, `map_height`, `map_resolution`                                                                               | Georeferenced satellite map and its geographic information. `Map_GPS_1` and `Map_GPS_2` specify the GPS coordinates of two reference corners used for geo-registration. |
| **Initial State**          | `init_x`, `init_y`, `init_z`, `init_angle`                                                                                                                     | Initial UAV state, including map pixel coordinates, altitude (m), and heading angle (deg).                                                                              |
| **Camera Parameters**      | `img_width`, `img_height`, `fu`, `fv`, `cu`, `cv`                                                                                                              | Camera image resolution and intrinsic parameters.                                                                                                                       |
| **Visual Odometry**        | `pose_file`, `enabled_vo_obs`                                                                                                                                  | Visual odometry trajectory file (TUM format) and whether VO observations are fused.                                                                                     |
| **Homography Observation** | `enabled_homo_obs`                                                                                                                                             | Enable or disable homography observations in the Kalman filter.                                                                                                         |


### 4. Run absolute localization

```python
python3 main.py
```

### 5. Results
Localization results for the LT01 sequence in the AerialVL dataset.
<p align="center">
  <img src="aerialVL/LT01/ihn-2026-06-05-12-37-06/AerialVL_LT01_vo-s0~e1169-trajm.svg" width="700">
  <img src="aerialVL/LT01/ihn-2026-06-05-12-37-06/AerialVL_LT01_vo-s0~e1169-err.svg" width="700">
</p>

## Acknowledgements

- Datesets
  - [Google Earth](https://github.com/placeforyiming/CVPR21-Deep-Lucas-Kanade-Homography)
  - [AerialVL](https://github.com/hmf21/AerialVL)
  - [Village](https://github.com/hmgoforth/gps-denied-uav-localization)
- Open-source projects
  - [ICRA 2019](https://github.com/hmgoforth/gps-denied-uav-localization)
  - [IHN](https://github.com/imdumpl78/IHN)
  - [UAVLocation](https://github.com/hmf21/UAVLocalization)

## Cite
If you think our work useful for your research, please cite:

```
@misc{li_kf_homo_2022,
  title     = {Robust 6-DoF Absolute Visual Localization for UAVs via Deep Homography Estimation},
  language  = {en},
  publisher = {tgrs},
  author    = {Li, Ban and Geng, Jianghui and Zhang, Hongping and Wang, Feng},
  year      = {2026},
}
```

