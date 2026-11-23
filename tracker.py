import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter

data = np.genfromtxt(
    "data/tracker_test_3.csv",
    skip_header=2,
    delimiter=None,
    usecols=(0, 1, 2),  
    invalid_raise=False,
)

# 1. & 2. Extract and clean data
t = data[:, 0]
x = data[:, 1]
y = data[:, 2]  

valid_mask = ~np.isnan(t) & ~np.isnan(x) & ~np.isnan(y)  
t = t[valid_mask]
x = x[valid_mask]
y = y[valid_mask]

# 3. Savitzky-Golay Filtering (替代全局 polyfit)
dt = np.mean(np.diff(t))  # 计算时间步长，求导时必须传入
win = 11                 # 滑动窗口长度（必须是奇数，且大于 poly）
poly = 2                  # 局部多项式阶数（建议 2 或 3）

# 平滑后的位移 (deriv=0)
x_fit = savgol_filter(x, window_length=win, polyorder=poly, delta=dt, deriv=0)
y_fit = savgol_filter(y, window_length=win, polyorder=poly, delta=dt, deriv=0)

# 平滑后的一阶导数：速度 (deriv=1)
vx_fit = savgol_filter(x, window_length=win, polyorder=poly, delta=dt, deriv=1)
vy_fit = savgol_filter(y, window_length=win, polyorder=poly, delta=dt, deriv=1)

# 平滑后的二阶导数：加速度 (deriv=2)
ax_fit = savgol_filter(x, window_length=win, polyorder=poly, delta=dt, deriv=2)
ay_fit = savgol_filter(y, window_length=win, polyorder=poly, delta=dt, deriv=2)

# 总速度与总加速度
v_total = np.sqrt(vx_fit**2 + vy_fit**2)
a_total = np.sqrt(ax_fit**2 + ay_fit**2)

# 4. Plotting
plt.figure(figsize=(12, 10), dpi=100)

# 1: Position x(t) and y(t) 

plt.subplot(4, 1, 1)
plt.plot(-x, y, "bo", label="Données expérimentales (x, y)", alpha=0.5, markersize=4)
plt.plot(-x_fit, y_fit, "r-", label="Ajustement polynomial", linewidth=2)
plt.title("Trajectoire de la Masse A ($y$ vs $x$)", fontsize=12, fontweight="bold")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="best", fontsize=9)

plt.subplot(4, 1, 2)
plt.scatter(t, -x, color="blue", label="Data $x$", s=20, alpha=0.7, zorder=3)
plt.plot(t, -x_fit, color="blue", linestyle="--", label="Fit $x$", linewidth=2)
plt.scatter(t, y, color="red", label="Data $y$", s=20, alpha=0.7, zorder=3)
plt.plot(t, y_fit, color="red", linestyle="--", label="Fit $y$", linewidth=2)
plt.title("Mass A - Positions $x$ & $y$ vs Time $t$", fontsize=12, fontweight="bold")
plt.xlabel("Time $t$ (s)")
plt.ylabel("Position (m)")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="best", fontsize=9)

# 2: x-y


# 3: v(t)
plt.subplot(4, 1, 3)
plt.plot(t, -vx_fit, label="Vitesse $v_x$ (m/s)", color="blue")
plt.plot(t, vy_fit, label="Vitesse $v_y$ (m/s)", color="green")
plt.plot(t, v_total, label="Vitesse totale $V_{tot}$ (m/s)", color="red", linestyle="--")
plt.title("Vitesses dérivées", fontsize=12, fontweight="bold")
plt.xlabel("Time $t$ (s)")
plt.ylabel("Vitesse (m/s)")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="best", fontsize=9)

# 4: a(t)
plt.subplot(4, 1, 4)
plt.plot(t, -ax_fit, label="Accélération $a_x$ (m/s²)", color="blue")
plt.plot(t, ay_fit, label="Accélération $ay$ (m/s²)", color="green")
plt.title("Accélérations dérivées", fontsize=12, fontweight="bold")
plt.xlabel("Time $t$ (s)")
plt.ylabel("Accélération (m/s²)")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="best", fontsize=9)

plt.tight_layout()
plt.show()