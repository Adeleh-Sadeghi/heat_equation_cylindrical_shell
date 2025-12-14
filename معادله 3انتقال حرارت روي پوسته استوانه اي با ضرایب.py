import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
from tabulate import tabulate

# تعریف پارامترهای مسئله
r1, r2 = 0.1, 0.2   # شعاع داخلی و خارجی (برحسب متر)
L = 0.5             # طول استوانه (برحسب متر)
Nr, Nz = 20, 20     # تعداد نقاط شبکه در جهت r و z
dr = (r2 - r1) / (Nr - 1)  # فاصله مش در جهت r
dz = L / (Nz - 1)          # فاصله مش در جهت z

# پارامترهای ماده
rho = 7800  # چگالی (برحسب kg/m^3)
cp = 500    # ظرفیت حرارتی ویژه (برحسب J/kg.C)
k = 50      # هدایت حرارتی (برحسب W/m.C)

# ایجاد مش در راستای r و z
r = np.linspace(r1, r2, Nr)
z = np.linspace(0, L, Nz)
R, Z = np.meshgrid(r, z, indexing='ij')

# مقداردهی اولیه دما
T = np.ones((Nr, Nz)) * 50  # مقدار اولیه تقریبی
T_old = np.zeros((Nr, Nz))
error_table = []

# اعمال شرایط مرزی
T[0, :] = 100   # در r = r1
T[-1, :] = 20   # در r = r2
T[:, 0] = 100   # در z = 0
T[:, -1] = 40   # در z = L

# حل عددی با روش گاوس-سایدل
max_iter = 5000
tol = 1e-6

for iteration in range(max_iter):
    T_old[:, :] = T[:, :]
    
    for i in range(1, Nr - 1):
        for j in range(1, Nz - 1):
            r_i = r[i]
            # استفاده از معادله گسسته شده با k, rho, c_p
            T[i, j] = (
                (T[i+1, j] + T[i-1, j]) / dr**2 +
                (T[i, j+1] + T[i, j-1]) / dz**2 +
                (1 / (2 * r_i * dr)) * (T[i+1, j] - T[i-1, j])
            ) / (2 / dr**2 + 2 / dz**2 + (rho * cp) / k)
    
    # محاسبه خطا
    max_change = np.max(np.abs(T - T_old))
    error_table.append([iteration, max_change])
    print(f"Iteration {iteration}: Max Change = {max_change:.6f}")
    
    if max_change < tol:
        print("Solution Converged!")
        break

# نمایش نتایج انتقال دما دو بعدی
plt.figure(figsize=(8,6))
plt.contourf(z, r, T, 20, cmap='jet')
plt.colorbar(label="Temperature (°C)")
plt.xlabel("z (m)")
plt.ylabel("r (m)")
plt.title("Temperature Distribution in Cylindrical Shell")
plt.show()

# نمایش مقدار نهایی ماتریس دما
print("Final Temperature Distribution:")
print(T)

# نمایش جدول خطا با کادربندی
error_df = pd.DataFrame(error_table, columns=["Iteration", "Max Change"])
print("\nError Table:")
print(tabulate(error_df, headers="keys", tablefmt="grid"))

# نمایش انتقال دما به صورت سه‌بعدی
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(Z, R, T, cmap='jet')
ax.set_xlabel("z (m)")
ax.set_ylabel("r (m)")
ax.set_zlabel("Temperature (°C)")
ax.set_title("3D Temperature Distribution in Cylindrical Shell")
plt.show()
