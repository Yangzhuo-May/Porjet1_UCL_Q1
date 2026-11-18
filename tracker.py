import matplotlib.pyplot as plt
import numpy as np

data = np.genfromtxt(
    "data/massA_test_1.csv",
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

# 3. Polynomial Fit (分别对 x 和 y 进行二次多项式拟合)
fit_coeffs_x = np.polyfit(t, x, 2)
x_fit = np.polyval(fit_coeffs_x, t)

fit_coeffs_y = np.polyfit(t, y, 2)  # 新增：对 y 进行拟合
y_fit = np.polyval(fit_coeffs_y, t)  # 新增：计算 y 的拟合值

# 4. Plotting
plt.figure(figsize=(9, 5), dpi=100)

# 绘制 x 相关数据
plt.scatter(
    t, x, color="blue", label="Experimental Data $x$ (Mass A)", s=25, zorder=3
)
plt.plot(
    t, x_fit, color="blue", linestyle="--", label="Polynomial Fit $x$", linewidth=2
)

# 绘制 y 相关数据（已修正原代码中的变量未定义错误）
plt.scatter(
    t, y, color="red", label="Experimental Data $y$ (Mass A)", s=25, zorder=3
)
plt.plot(
    t, y_fit, color="red", linestyle="--", label="Polynomial Fit $y$", linewidth=2
)

# 5. Labels & Layout
plt.title("Mass A - Position $x$ & $y$ vs Time $t$", fontsize=14, fontweight="bold")
plt.xlabel("Time $t$ (s)", fontsize=12)
plt.ylabel("Position (m)", fontsize=12)
plt.legend(fontsize=10)
plt.grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.show()