# KF-HomoVAL

> **The software and documentation will be completed after the paper is accepted.**

## Introduction

Accurate absolute localization is essential to Unmanned Aerial Vehicles (UAVs) operating in low-altitude environments. Global Navigation Satellite System (GNSS) signals are weak and susceptible to interference, making them unreliable in the case of absolute positioning. Absolute Visual Localization (AVL), which matches onboard images with geo-referenced satellite maps, provides a viable alternative in GNSS-denied scenarios.  However, many existing approaches rely on an assumption of similarity transformation between images to be aligned, which is often violated by non-zero horizontal angles in practice,  leading to localization bias and fragility to appearance variations. This paper proposes a visual alignment localization method that estimates the full homography between UAV and satellite images and fuses it with incremental motion observations. By jointly estimating orientation and position, the proposed method substantially reduces localization bias and improves robustness. Experimental results on real-world datasets demonstrate that our method achieves an average localization error reduction of approximately 60% for UAV flight sequences with non-zero horizontal attitude angles.



## Get-Started

1. Dependences install

```shell
pip install -r requirements.txt
```

2. AerialVL Dataset prepare

3. Check the configure file: `aerialVL/configLT-01.jsonc`

4. Run absolute localization

```python
python3 main_kf_inv.py
```



## Absolute Visual Localization Pipline

<img src="fig/pipline.png" alt="示意图" width="540">

## Acknowledgements

- Datesets
  - [Google Earth](https://github.com/placeforyiming/CVPR21-Deep-Lucas-Kanade-Homography)
  - [AerialVL](https://github.com/hmf21/AerialVL)
- Open-source projects
  - [ICRA 2019](https://github.com/hmgoforth/gps-denied-uav-localization)
  - [IHN](https://github.com/imdumpl78/IHN)
  - [UAVLocation](https://github.com/hmf21/UAVLocalization)



## Cite

