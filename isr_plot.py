import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.interpolate import griddata
import os

# ==================== 配置文件路径 ====================
file_path = r'C:\Users\12238\Downloads\MAD6400_2024-09-02_beata_60@uhfa.hdf5'

# ==================== 输出目录 ====================
# 结构：<HDF5所在目录>/ISR_output/png/
#                                 /excel/
base_name  = os.path.splitext(os.path.basename(file_path))[0]
root_dir   = os.path.dirname(file_path)
output_dir = os.path.join(root_dir, 'ISR_output')
png_dir    = os.path.join(output_dir, 'png')
excel_dir  = os.path.join(output_dir, 'excel')
os.makedirs(png_dir,   exist_ok=True)
os.makedirs(excel_dir, exist_ok=True)

# ==================== 读取 HDF5 数据 ====================
print(f"正在读取文件: {file_path}")
with h5py.File(file_path, 'r') as f:
    dataset_name = 'Table Layout' if 'Table Layout' in f['Data'] else 'Table_Layout'
    data = f[f'Data/{dataset_name}'][:]

    time_unix = data['ut1_unix']
    altitude  = data['gdalt']
    ne        = data['ne']
    dne       = data['dne']

# ==================== 数据清洗 ====================
valid_mask = (ne > 0) & (dne < ne) & (~np.isnan(ne))
time_clean = time_unix[valid_mask]
alt_clean  = altitude[valid_mask]
ne_clean   = ne[valid_mask]

log_ne = np.log10(ne_clean)

# ==================== 自动获取范围 ====================
# colorbar min/max
vmin = np.nanmin(log_ne)
vmax = np.nanmax(log_ne)
print(f"Log10(Ne) 范围: [{vmin:.2f}, {vmax:.2f}]")

# 高度范围（向下/向上取整到 10 km）
alt_min = np.floor(alt_clean.min() / 10) * 10
alt_max = np.ceil(alt_clean.max()  / 10) * 10
print(f"高度范围: [{alt_min:.0f}, {alt_max:.0f}] km")

# 时间范围（从实际数据读取，不做任何扩展）
time_start_dt = pd.to_datetime(time_clean.min(), unit='s')
time_end_dt   = pd.to_datetime(time_clean.max(), unit='s')
print(f"时间范围: {time_start_dt}  ~  {time_end_dt} UTC")

# 从文件名提取日期用于标题（格式：MAD6400_YYYY-MM-DD_...）
parts = base_name.split('_')
date_str = parts[1] if len(parts) > 1 else ''

# ==================== 图1：原始散点图 ====================
print("正在绘制原始散点图...")

time_dt_scatter = pd.to_datetime(time_clean, unit='s')

fig1, ax1 = plt.subplots(figsize=(12, 6), dpi=150)
sc = ax1.scatter(
    time_dt_scatter, alt_clean, c=log_ne,
    cmap='turbo', s=2, vmin=vmin, vmax=vmax
)
cbar1 = plt.colorbar(sc, ax=ax1)
cbar1.set_label('Log$_{10}$(Ne) [m$^{-3}$]', fontsize=12)

ax1.set_xlabel('Time (UTC)', fontsize=12)
ax1.set_ylabel('Altitude (km)', fontsize=12)
ax1.set_title(
    f'EISCAT Tromsø UHF Radar - Electron Density (Ne) Scatter - {date_str}',
    fontsize=14
)
ax1.set_xlim(time_start_dt, time_end_dt)
ax1.set_ylim(alt_min, alt_max)
ax1.xaxis.set_major_locator(mdates.AutoDateLocator())
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
plt.xticks(rotation=45)
plt.tight_layout()

scatter_png = os.path.join(png_dir, f'{base_name}_scatter.png')
plt.savefig(scatter_png, dpi=150, bbox_inches='tight')
print(f"散点图已保存至: {scatter_png}")
plt.close(fig1)

# ==================== 网格化与插值填充 ====================
time_grid = np.linspace(time_clean.min(), time_clean.max(), 500)
alt_grid  = np.linspace(alt_min, alt_max, 300)

XI, YI = np.meshgrid(time_grid, alt_grid)

print("正在执行网格插值，请稍候...")
ZI = griddata(
    (time_clean, alt_clean), log_ne,
    (XI, YI), method='linear'
)

XI_datetime = pd.to_datetime(XI.flatten(), unit='s').values.reshape(XI.shape)

# ==================== 图2：插值填充热力图 ====================
print("正在绘制插值填充图...")

fig2, ax2 = plt.subplots(figsize=(12, 6), dpi=150)
mesh = ax2.pcolormesh(
    XI_datetime, YI, ZI,
    cmap='turbo', shading='auto',
    vmin=vmin, vmax=vmax
)
cbar2 = plt.colorbar(mesh, ax=ax2)
cbar2.set_label('Log$_{10}$(Ne) [m$^{-3}$]', fontsize=12)

ax2.set_xlabel('Time (UTC)', fontsize=12)
ax2.set_ylabel('Altitude (km)', fontsize=12)
ax2.set_title(
    f'EISCAT Tromsø UHF Radar - Electron Density (Ne) Interpolated - {date_str}',
    fontsize=14
)
ax2.set_xlim(time_start_dt, time_end_dt)
ax2.set_ylim(alt_min, alt_max)
ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
plt.xticks(rotation=45)
plt.tight_layout()

filled_png = os.path.join(png_dir, f'{base_name}_filled.png')
plt.savefig(filled_png, dpi=150, bbox_inches='tight')
print(f"插值图已保存至: {filled_png}")
plt.close(fig2)

# ==================== 保存填充数据到 Excel ====================
print("正在保存填充数据到 Excel...")

# 行 = 时间，列 = 高度
time_labels = pd.to_datetime(time_grid, unit='s').strftime('%Y-%m-%d %H:%M:%S')
alt_labels  = [f'{a:.1f}' for a in alt_grid]

df_zi = pd.DataFrame(
    ZI.T,                     # 转置：插值结果原为 (高度, 时间)，转为 (时间, 高度)
    index=time_labels,
    columns=alt_labels
)
df_zi.index.name   = 'Time (UTC)'
df_zi.columns.name = 'Altitude (km)'

excel_path = os.path.join(excel_dir, f'{base_name}.xlsx')
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    df_zi.to_excel(writer, sheet_name='Log10_Ne_Grid')

print(f"填充数据已保存至: {excel_path}")
print("全部完成。")
