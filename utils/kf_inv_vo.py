import numpy as np
import cv2
import sympy as sp
from scipy.spatial.transform import Rotation as R

# add VO observation


class EKFHomoVAL:
    def __init__(self, initial_state, data_config):
        """
        初始化扩展卡尔曼滤波器

        参数:
        initial_state: 初始状态向量 (8x1)
        initial_covariance: 初始协方差矩阵 (8x8)
        process_noise: 过程噪声矩阵 (8x8)
        measurement_noise: 测量噪声矩阵 (9x9)
        """
        self.state = initial_state  # 状态向量: [x, y, dx, dy, z, φ, θ, ψ, f]^T
        self.pre_state = None
        self.vo_avaliable = False
        self.P = np.diag([100, 100, 25, 25, 400,
                          4e-2, 4e-2, 1e-2, 4e-6])  # 状态协方差矩阵
        self.Q = np.diag([4, 4, 1, 1, 4,
                          1e-4, 1e-4, 4e-4, 0.0])

        self.R = np.diag([64, 64, 64, 64, 64, 64, 64, 64, 0.001,
                         0.001, 0.001, 0.001])  # 测量噪声协方差矩阵

        # 状态转移矩阵 (8x8)
        self.F = np.array([
            [1, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 1]
        ])

        fu = data_config["fu"]
        fv = data_config["fv"]
        cu = data_config["cu"]
        cv = data_config["cv"]

        self.k_u = np.array([
            [fu, 0, 0],
            [0, fv, 0],
            [0, 0, 1]
        ])
        self.k_s = np.array([
            [1/data_config['map_resolution'], 0, 0],
            [0, 1/data_config['map_resolution'], 0],
            [0, 0, 1]
        ])

        img_h, img_w = data_config["opt_img_height"], data_config["opt_img_width"]

        self.corners = np.array([
            [-img_w/2, -img_w/2, img_w/2, img_w/2],
            [-img_h/2, img_h/2, -img_h/2, img_h/2],
            [1, 1, 1, 1]
        ])

        self.init_jacobian()

    def init_jacobian(self):
        self.x_sp, self.y_sp, self.dx_sp, self.dy_sp, self.z_sp, self.phi_sp, self.theta_sp, self.psi_sp, self.f_sp = sp.symbols(
            'x y dx, dy, z phi theta psi f', real=True)
        cpsi = sp.cos(self.psi_sp)
        spsi = sp.sin(self.psi_sp)
        cthe = sp.cos(self.theta_sp)
        # sthe = sp.sin(self.theta_sp)
        cphi = sp.cos(self.phi_sp)
        # sphi = sp.sin(self.phi_sp)
        tthe = sp.tan(self.theta_sp)
        tphi = sp.tan(self.phi_sp)
        x, y, z = (self.x_sp, self.y_sp, self.z_sp)

        # H = sp.Matrix([
        #     [cpsi*cthe, cpsi*sthe*sphi-spsi*cphi,
        #         self.x_sp+cpsi*sthe*cphi+spsi*sphi],
        #     [spsi*cthe, spsi*sthe*sphi+cpsi*cphi,
        #         self.y_sp+spsi*sthe*cphi-cpsi*sphi],
        #     [-sthe, cthe*sphi, self.z_sp+cthe*cphi]
        # ])
        # # 观测 = 投影 (简化版：取前三列 * 位置)
        # H = H / (self.x_sp+cthe*cphi)

        # 定义 H 矩阵元素
        H11 = -(z - 1) * cpsi/cphi - x * tthe / cphi
        H21 = -(z - 1) * spsi/cphi - y * tthe / cphi
        H31 = -tthe / cphi

        H12 = -(z - 1) * (cpsi * tthe * tphi - spsi/cthe) + x * tphi
        H22 = -(z - 1) * (spsi * tthe * tphi + cpsi/cthe) + y * tphi
        H32 = tphi

        H13 = -(z - 1) * (cpsi * tthe + spsi*tphi/cthe) + x
        H23 = -(z - 1) * (spsi * tthe - cpsi*tphi/cthe) + y

        H = sp.Matrix([
            [H11, H12, H13],
            [H21, H22, H23],
            [H31, H32, 1.0]
        ])

        ku = sp.Matrix(np.linalg.inv(self.k_u))
        ks = sp.Matrix(self.k_s)
        H = ks @ H @ ku

        corners = sp.Matrix(self.corners)
        corners = H @ corners
        # H = sp.Matrix(H.reshape(9, 1)[:-1])
        corners = corners.reshape(12, 1)

        self.h_jacobian = corners.jacobian(
            [self.x_sp, self.y_sp, self.dx_sp, self.dy_sp, self.z_sp, self.phi_sp, self.theta_sp, self.psi_sp, self.f_sp])

    def predict(self, vo_pose=None):
        def incre_vo(state, incre_pose):
            state = state.reshape(-1)
            p_k = state[[0, 1, 4]]
            R_k = R.from_euler('ZYX', state[[7, 6, 5]])
            dp = incre_pose[1:4] / [0.008, 0.008, 0.008]

            p_k1 = p_k + R_k.apply(dp)
            e_k1 = state[[7, 6, 5]] + incre_pose[[4, 5, 6]]

            # 严格姿态递推
            # dR = R.from_euler('ZYX', incre_pose[[4, 5, 6]])
            # R_k1 = R_k * dR
            # e_k1 = R_k1.as_euler('ZYX', degrees=False)

            curr_state = np.array(
                [p_k1[0], p_k1[1], p_k1[0]-p_k[0], p_k1[1]-p_k[1], p_k[2], e_k1[2], e_k1[1], e_k1[0], state[-1]])
            # self.state = self.F @ self.state

            return curr_state.reshape(-1, 1)

        if vo_pose is not None:
            # self.state = incre_vo(self.state, vo_pose)
            R_k = R.from_euler('ZYX', self.state[[7, 6, 5]].reshape(-1))
            dp = R_k.apply(vo_pose[1:4])[:-1]
            # self.state[[2, 3], :] = dp.reshape(-1, 1)
            self.state[[2, 3, 8], :] = self.__update_v(dp.reshape(-1, 1))

            self.state = self.F @ self.state + np.array(
                [0, 0, 0, 0, 0, vo_pose[6], vo_pose[5], vo_pose[4], 0]).reshape(-1, 1)

            self.vo_avaliable = True
        else:
            self.pre_state = self.state
            # 状态预测
            self.state = self.F @ self.state
            self.vo_avaliable = False
        # 协方差预测
        self.P = self.F @ self.P @ self.F.T + self.Q

    def h(self, state):
        """
        非线性观测模型
        输入: x = [x, y, dx, dy, z, phi, theta, psi]
        输出: z (3x1)
        """
        x, y, _, _, z, phi, theta, psi, f = state.flatten()
        cpsi = np.cos(psi)
        spsi = np.sin(psi)
        cthe = np.cos(theta)
        sthe = np.sin(theta)
        cphi = np.cos(phi)
        sphi = np.sin(phi)
        tthe = np.tan(theta)
        tphi = np.tan(phi)

        # # 旋转矩阵
        # H = np.array([
        #     [cpsi*cthe, cpsi*sthe*sphi - spsi*cphi, x+cpsi*sthe*cphi+spsi*sphi],
        #     [spsi*cthe, spsi*sthe*sphi + cpsi*cphi, y+spsi*sthe*cphi-cpsi*sphi],
        #     [-sthe,     cthe*sphi,                  z+cthe*cphi]
        # ])
        # # 观测 = 投影 (简化版：取前三列 * 位置)
        # H = H / (z+cthe*cphi)

        H11 = -(z - 1) * cpsi/cphi - x * tthe / cphi
        H21 = -(z - 1) * spsi/cphi - y * tthe / cphi
        H31 = -tthe / cphi
        H12 = -(z - 1) * (cpsi * tthe * tphi - spsi/cthe) + x * tphi
        H22 = -(z - 1) * (spsi * tthe * tphi + cpsi/cthe) + y * tphi
        H32 = tphi
        H13 = -(z - 1) * (cpsi * tthe + spsi*tphi/cthe) + x
        H23 = -(z - 1) * (spsi * tthe - cpsi*tphi/cthe) + y
        H33 = 1
        H = np.array([
            [H11, H12, H13],
            [H21, H22, H23],
            [H31, H32, H33]
        ])

        H = self.k_s @ H @ np.linalg.inv(self.k_u)

        corners = H @ self.corners
        # corners = corners / corners[-1]

        # curr_H = self.get_homo(state)
        # print(curr_H)
        # H = np.linalg.inv(curr_H) @ H

        return corners.reshape(12, 1)  # H.reshape(9, 1)[:-1]

    def H_jacobian(self, state):
        """
        计算观测方程的Jacobian (H矩阵).
        实际推导较复杂，这里用数值近似。
        x = [x, y, dx, dy, z, phi, theta, psi, f]
        """
        x, y, dx, dy, z, phi, theta, psi, f = state.flatten()

        vals = {self.x_sp: x, self.y_sp: y, self.z_sp: z, self.dx_sp: dx, self.dy_sp: dy, self.phi_sp: phi,
                self.theta_sp: theta, self.psi_sp: psi, self.f_sp: f}   # 这里换成你需要的角度（弧度）
        H = np.array(self.h_jacobian.evalf(subs=vals)).astype(np.float64)

        # H = np.vstack([H, np.zeros((1, 9))])
        # curr_H = self.get_homo(state)
        # print(curr_H)
        # H = np.kron(np.eye(3), np.linalg.inv(curr_H)) @ H

        return H

    def update(self, z):
        # 观测预测
        z_pred = self.h(self.state)
        H = self.H_jacobian(self.state)

        y = z - z_pred  # 残差

        yy = y.reshape(-1)**2
        lambda_ = yy / self.R.diagonal()
        lambda_[lambda_ < 1.0] = 1.0

        # 卡尔曼增益
        if self.vo_avaliable:
            outliers = (lambda_ > 6.0)
            y[outliers] = 0
            outliers_count = outliers.reshape(3, -1).any(axis=0)
            outliers_count = outliers[-4:].any()
            if np.sum(outliers_count) >= 2:
                print(
                    "\033[31mIgnore large error homography observation.\033[0m")
                return y.reshape(-1)
            R_adj = lambda_ ** 2 * self.R
        else:
            R_adj = self.R

        S = H @ self.P @ H.T + R_adj

        K = self.P @ H.T @ np.linalg.inv(S)

        # 更新
        delta_state = K @ y
        # delta_state[[5, 6], :] = np.clip(
        #     delta_state[[5, 6], :], -2e-2, 2e-2)  # 限制姿态更新幅度，防止发散

        self.state = self.state + delta_state
        I = np.eye(9)
        self.P = (I - K @ H) @ self.P

        return y.reshape(-1)

    def h_pnp(self, state, points_3d):
        Rot = R.from_euler('ZYX', state[[7, 6, 5]].reshape(-1)).as_matrix()
        T = np.array(state[[0, 1, 4]])
        pc = Rot.T @ (points_3d - T)
        pc /= pc[-1, :]
        z = self.k_u @ pc
        z = z[:-1, :].reshape((-1, 1))
        return z

    def H_jacobian_pnp(self, state, points_3d):
        """
        计算 PnP 观测雅可比矩阵 H (2N × 6)
        每一行对应 [du/dx, du/dy, du/dz, du/roll, du/pitch, du/yaw]
                            [dv/dx, dv/dy, dv/dz, dv/roll, dv/pitch, dv/yaw]

        输入:
            camera_pose: [x, y, z, roll, pitch, yaw]  (弧度)
            points_3d: (N, 3)  3D点世界坐标
            K: 相机内参 3x3
        输出:
            H: (2*N, 6) 雅可比矩阵
        """
        fx = self.k_u[0, 0]
        fy = self.k_u[1, 1]
        cx = self.k_u[0, 2]
        cy = self.k_u[1, 2]

        Rot = R.from_euler('ZYX', state[[7, 6, 5]].reshape(-1)).as_matrix()
        T = np.array(state[[0, 1, 4]])

        N = points_3d.shape[1]
        H = np.zeros((2*N, 9))

        pc = Rot.T @ (points_3d - T)

        for i in range(N):
            # 世界点 -> 相机坐标系
            Xc, Yc, Zc = pc[:, 0]

            # 防止除零
            inv_z = 1.0 / (Zc + 1e-10)
            inv_z2 = inv_z * inv_z

            # 雅可比子块 (2x6)
            Hi = np.zeros((2, 6))

            # 对平移 x,y,z
            Hi[0, 0] = -fx * inv_z
            Hi[0, 1] = 0
            Hi[0, 2] = fx * Xc * inv_z2

            Hi[1, 0] = 0
            Hi[1, 1] = -fy * inv_z
            Hi[1, 2] = fy * Yc * inv_z2

            # 对旋转 roll, pitch, yaw
            # 这是工程上最常用的近似（精确推导结果）
            Hi[0, 3] = fy * Yc * Xc * inv_z2
            Hi[0, 4] = -fy * (1 + Xc**2 * inv_z2)
            Hi[0, 5] = fy * Yc * inv_z

            Hi[1, 3] = -fx * (1 + Yc**2 * inv_z2)
            Hi[1, 4] = fx * Xc * Yc * inv_z2
            Hi[1, 5] = -fx * Xc * inv_z

            H[2*i:2*i+2, [0, 1, 4, 5, 6, 7]] = Hi

        return H

    def update_pnp(self, z, points_3d, R):
        z_pred = self.h_pnp(self.state, points_3d)
        H = self.H_jacobian_pnp(self.state, points_3d)

        y = z - z_pred  # 残差

        yy = y.reshape(-1)**2
        lambda_ = yy / R.diagonal()
        lambda_[lambda_ < 1.0] = 1.0

        # 卡尔曼增益
        if self.vo_avaliable:
            outliers = (lambda_ > 6.0)
            y[outliers] = 0
            outliers_count = outliers.reshape(3, -1).any(axis=0)
            # outliers_count = outliers[-4:].any()
            # if np.sum(outliers_count) >= 2:
            #     print(
            #         "\033[31mIgnore large error homography observation.\033[0m")
            #     return y.reshape(-1)
            R_adj = lambda_ ** 2 * R
        else:
            R_adj = lambda_ ** 2 * R

        S = H @ self.P @ H.T + R_adj

        K = self.P @ H.T @ np.linalg.inv(S)

        # 更新

        self.state = self.state + K @ y
        I = np.eye(9)
        self.P = (I - K @ H) @ self.P

        return y.reshape(-1)

    def __h_vo(self, state):
        dp = state[[0, 1, 4], 0] - self.pre_state[[0, 1, 4], 0]
        pre_R = R.from_euler(
            'ZYX', self.pre_state[[7, 6, 5], 0]).as_matrix()

        dp = np.linalg.inv(pre_R) @ dp * state[-1]

        de = state[[7, 6, 5], 0] - self.pre_state[[7, 6, 5], 0]

        return np.array([[*dp, *de]]).transpose()

    def __H_jacobian_vo(self, state):
        H = np.zeros((6, 9))
        pre_R = R.from_euler(
            'ZYX', self.pre_state[[7, 6, 5], 0]).as_matrix()

        H[:3, [0, 1, 4]] = np.linalg.inv(pre_R) * state[-1]
        H[3:6, [7, 6, 5]] = np.eye(3)
        # H[:3, 8] = np.linalg.inv(
        #     pre_R) @ (state[[0, 1, 4], 0] - self.pre_state[[0, 1, 4], 0])

        return H

    def __update_vo(self, z, zR):
        # VO 观测，dx，dy，dz，d\phi, d\theta, d\psi
        # 严格来说，需要把相对位姿施加在上一历元状态，得到对当前状态的观测
        def incre_vo(state, incre_pose):
            state = state.reshape(-1)
            p_k = state[[0, 1, 4]]
            R_k = R.from_euler('ZYX', state[[7, 6, 5]])
            dp = incre_pose[1:4] / [0.008, 0.008, 0.008]

            p_k1 = p_k + R_k.apply(dp)

            # dR = R.from_euler('ZYX', incre_pose[[4, 5, 6]])
            # R_k1 = R_k * dR
            # e_k1 = R_k1.as_euler('ZYX', degrees=False)

            e_k1 = state[[7, 6, 5]] + incre_pose[[4, 5, 6]]

            curr_state = np.array(
                [p_k1[0], p_k1[1], 0, 0, p_k[2], e_k1[2], e_k1[1], e_k1[0], state[-1]])

            return curr_state.reshape(-1, 1)

        self.state = incre_vo(self.state, z)

        return
        z_pred = self.h_vo(self.state)
        H = self.H_jacobian_vo(self.state)

        # 卡尔曼增益
        S = H @ self.P @ H.T + zR
        K = self.P @ H.T @ np.linalg.inv(S)

        # 更新
        y = z - z_pred  # 残差
        self.state = self.state + K @ y
        # I = np.eye(9)
        # self.P = (I - K @ H) @ self.P

    def __update_v(self, dp):
        H = np.zeros((2, 3))
        H[:, :2] = np.diag([*self.state[-1], *self.state[-1]])
        H[:, [-1]] = self.state[2:4]
        S = H @ self.P[[2, 3, 8]][:, [2, 3, 8]
                                  ] @ H.T + np.diag([6e-10, 6e-10])
        K = self.P[[2, 3, 8]][:, [2, 3, 8]] @ H.T @ np.linalg.inv(S)

        y = dp - self.state[2:4]*self.state[-1]  # 残差

        self.P[[2, 3, 8]][:, [2, 3, 8]] = (
            np.eye(3) - K @ H) @ self.P[[2, 3, 8]][:, [2, 3, 8]]

        return self.state[[2, 3, 8], :] + K @ y

    def get_homo(self, state):
        x, y, dx, dy, z, phi, theta, psi, _ = state.flatten()

        # x = (3640 - 12032/2) * 0.479
        # y = (1456 - 7424/2) * 0.479
        # z = 1 - self.k_u[0, 0] / self.k_s[0, 0]
        # psi = np.pi/2.0

        cpsi = np.cos(psi)
        spsi = np.sin(psi)
        cthe = np.cos(theta)
        sthe = np.sin(theta)
        cphi = np.cos(phi)
        sphi = np.sin(phi)
        tthe = np.tan(theta)
        tphi = np.tan(phi)

        H11 = -(z - 1) * cpsi
        H21 = -(z - 1) * spsi
        H31 = -0.0
        H12 = (z - 1) * spsi
        H22 = -(z - 1) * cpsi
        H32 = 0.0
        H13 = -(z - 1) * (cpsi * tthe + spsi*tphi/cthe) + x
        H23 = -(z - 1) * (spsi * tthe - cpsi*tphi/cthe) + y
        H33 = 1
        # H11 = -(z - 1) * cpsi/cphi - x * tthe / cphi
        # H21 = -(z - 1) * spsi/cphi - y * tthe / cphi
        # H31 = -tthe / cphi
        # H12 = -(z - 1) * (cpsi * tthe * tphi - spsi/cthe) + x * tphi
        # H22 = -(z - 1) * (spsi * tthe * tphi + cpsi/cthe) + y * tphi
        # H32 = tphi
        # H13 = -(z - 1) * (cpsi * tthe - spsi*tphi/cthe) + x
        # H23 = -(z - 1) * (spsi * tthe - cpsi*tphi/cthe) + y
        # H33 = 1

        h_matrix = np.array([
            [H11, H12, H13],
            [H21, H22, H23],
            [H31, H32, H33]
        ])

        h_matrix = self.k_s @ h_matrix @ np.linalg.inv(self.k_u)

        return h_matrix

    def get_homo_with_pers(self, state):
        x, y, dx, dy, z, phi, theta, psi, _ = state.flatten()

        cpsi = np.cos(psi)
        spsi = np.sin(psi)
        cthe = np.cos(theta)
        sthe = np.sin(theta)
        cphi = np.cos(phi)
        sphi = np.sin(phi)
        tthe = np.tan(theta)
        tphi = np.tan(phi)

        H11 = -(z - 1) * cpsi/cphi - x * tthe / cphi
        H21 = -(z - 1) * spsi/cphi - y * tthe / cphi
        H31 = -tthe / cphi
        H12 = -(z - 1) * (cpsi * tthe * tphi - spsi/cthe) + x * tphi
        H22 = -(z - 1) * (spsi * tthe * tphi + cpsi/cthe) + y * tphi
        H32 = tphi
        H13 = -(z - 1) * (cpsi * tthe + spsi*tphi/cthe) + x
        H23 = -(z - 1) * (spsi * tthe - cpsi*tphi/cthe) + y
        H33 = 1

        h_matrix = np.array([
            [H11, H12, H13],
            [H21, H22, H23],
            [H31, H32, H33]
        ])

        h_matrix = self.k_s @ h_matrix @ np.linalg.inv(self.k_u)

        return h_matrix

    def get_pos(self):
        # x, y, dx, dy, z, phi, theta, psi = self.state.flatten()
        # cos_psi = np.cos(psi)
        # sin_psi = np.sin(psi)
        # cos_theta = np.cos(theta)
        # sin_theta = np.sin(theta)
        # cos_phi = np.cos(phi)
        # sin_phi = np.sin(phi)

        # R = np.array([
        #     [cos_psi*cos_theta, cos_psi*sin_theta*sin_phi - sin_psi *
        #         cos_phi, cos_psi*sin_theta*cos_phi + sin_psi*sin_phi],
        #     [sin_psi*cos_theta, sin_psi*sin_theta*sin_phi + cos_psi *
        #         cos_phi, sin_psi*sin_theta*cos_phi - cos_psi*sin_phi],
        #     [-sin_theta, cos_theta*sin_phi, cos_theta*cos_phi]
        # ])

        # t = -np.linalg.inv(R) @ np.array([[x], [y], [z]])

        return self.state.reshape(-1)[:2]
