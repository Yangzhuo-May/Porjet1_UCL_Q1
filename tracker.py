import matplotlib.pyplot as plt
import numpy as np

data = np.genfromtxt(
    "data/tracker_test_3.csv",
    skip_header=2,
    delimiter=None,
    usecols=(0, 1, 2),  # 修改：同时读取第0、1、2列 (t, x, y)
    converters={
        0: lambda s: float(s.replace(",", ".")),
        1: lambda s: float(s.replace(",", ".")),
        2: lambda s: float(s.replace(",", ".")),  # 新增：处理第2列 y
    },
    invalid_raise=False,
)

# 1. & 2. Extract and clean data
t = data[:, 0]
x = data[:, 1]
y = data[:, 2]  # 提取 y 数据

valid_mask = ~np.isnan(t) & ~np.isnan(x) & ~np.isnan(y)  # 同步过滤 NaN
t = t[valid_mask]
x = x[valid_mask]
y = y[valid_mask]

x = -x

deg = 2
coeffs_x = np.polyfit(t, x, deg)
coeffs_y = np.polyfit(t, y, deg)

dcoeffs_x = np.polyder(coeffs_x, 1)  # 一阶导数 (速度)
ddcoeffs_x = np.polyder(coeffs_x, 2)  # 二阶导数 (加速度)

dcoeffs_y = np.polyder(coeffs_y, 1)
ddcoeffs_y = np.polyder(coeffs_y, 2)

# 3. Polynomial Fit (分别对 x 和 y 进行二次多项式拟合)
fit_coeffs_x = np.polyfit(t, x, 2)
x_fit = np.polyval(fit_coeffs_x, t)

fit_coeffs_y = np.polyfit(t, y, 2)  # 新增：对 y 进行拟合
y_fit = np.polyval(fit_coeffs_y, t)  # 新增：计算 y 的拟合值

vx_fit = np.polyval(dcoeffs_x, t)
vy_fit = np.polyval(dcoeffs_y, t)
ax_fit = np.polyval(ddcoeffs_x, t)
ay_fit = np.polyval(ddcoeffs_y, t)

v_total = np.sqrt(vx_fit**2 + vy_fit**2)

# 4. Plotting
plt.figure(figsize=(12, 10), dpi=100)

# 子图 1：Position x(t) 和 y(t) 随时间变化及拟合曲线（你刚才想要保留的部分）
plt.subplot(4, 1, 1)
plt.scatter(t, x, color="blue", label="Data $x$", s=20, alpha=0.7, zorder=3)
plt.plot(t, x_fit, color="blue", linestyle="--", label="Fit $x$", linewidth=2)
plt.scatter(t, y, color="red", label="Data $y$", s=20, alpha=0.7, zorder=3)
plt.plot(t, y_fit, color="red", linestyle="--", label="Fit $y$", linewidth=2)
plt.title("Mass A - Positions $x$ & $y$ vs Time $t$", fontsize=12, fontweight="bold")
plt.xlabel("Time $t$ (s)")
plt.ylabel("Position (m)")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="best", fontsize=9)

# 子图 2：空间轨迹 x-y
plt.subplot(4, 1, 2)
plt.plot(x, y, "bo", label="Données expérimentales (x, y)", alpha=0.5, markersize=4)
plt.plot(x_fit, y_fit, "r-", label="Ajustement polynomial", linewidth=2)
plt.title("Trajectoire de la Masse A ($y$ vs $x$)", fontsize=12, fontweight="bold")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="best", fontsize=9)

# 子图 3：速度分量与合速度
plt.subplot(4, 1, 3)
plt.plot(t, vx_fit, label="Vitesse $v_x$ (m/s)", color="blue")
plt.plot(t, vy_fit, label="Vitesse $v_y$ (m/s)", color="green")
plt.plot(t, v_total, label="Vitesse totale $V_{tot}$ (m/s)", color="red", linestyle="--")
plt.title("Vitesses dérivées", fontsize=12, fontweight="bold")
plt.xlabel("Time $t$ (s)")
plt.ylabel("Vitesse (m/s)")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="best", fontsize=9)

# 子图 4：加速度分量
plt.subplot(4, 1, 4)
plt.plot(t, ax_fit, label="Accélération $a_x$ (m/s²)", color="blue")
plt.plot(t, ay_fit, label="Accélération $ay$ (m/s²)", color="green")
plt.title("Accélérations dérivées", fontsize=12, fontweight="bold")
plt.xlabel("Time $t$ (s)")
plt.ylabel("Accélération (m/s²)")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="best", fontsize=9)

plt.tight_layout()
plt.show()