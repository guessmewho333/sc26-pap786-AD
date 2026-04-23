from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D

# 1. 设置全局字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# 2. 读取数据（Excel 在上级目录 端到端实验/）
_data_dir = Path(__file__).resolve().parent.parent
df = pd.read_excel(_data_dir / "Amazon_qwen.xlsx", header=None)
# df = pd.read_excel(_data_dir / "端到端_JD_qwen.xlsx", header=None)
# row_starts = [1, 23, 45]


# 定义数据块起始位置
row_starts = [1, 27, 53]
col_starts = [0, 4, 8]

# 3. 设置画布
fig, axes = plt.subplots(3, 3, figsize=(8.5, 6))

# 辅助函数
def find_x_at_y(x_vals, y_vals, target_y=200):
    for i in range(len(x_vals) - 1):
        y1 = y_vals[i]
        y2 = y_vals[i+1]
        if (y1 <= target_y <= y2) or (y2 <= target_y <= y1):
            x1 = x_vals[i]
            x2 = x_vals[i+1]
            if y2 == y1: return x1
            x_target = x1 + (target_y - y1) * (x2 - x1) / (y2 - y1)
            return x_target
    return None

def extract_data_segment(df, start_row, col_idx):
    sub_df = df.iloc[start_row:start_row+24, col_idx:col_idx+3].reset_index(drop=True)
    vllm_data = {'RPS': [], 'Average': [], 'P99': []}
    xllm_data = {'RPS': [], 'Average': [], 'P99': []}
    xattn_data = {'RPS': [], 'Average': [], 'P99': []}
    current_section = None
    for i in range(len(sub_df)):
        val0 = str(sub_df.iloc[i, 0])
        if 'vllm' in val0.lower():
            current_section = 'vllm'
            continue
        if 'xllm' in val0.lower() and 'attention' not in val0.lower() and 'attenion' not in val0.lower():
            current_section = 'xllm'
            continue
        if 'xgr' in val0.lower() or 'attenion' in val0.lower() or 'attention' in val0.lower():
            current_section = 'xattn'
            continue
        if 'requests per second' in val0.lower():
            continue
        try:
            rps = float(sub_df.iloc[i, 0]) * 1024
            Average = float(sub_df.iloc[i, 1])
            p99 = float(sub_df.iloc[i, 2])
            if current_section == 'vllm':
                vllm_data['RPS'].append(rps)
                vllm_data['Average'].append(Average)
                vllm_data['P99'].append(p99)
            elif current_section == 'xllm':
                xllm_data['RPS'].append(rps)
                xllm_data['Average'].append(Average)
                xllm_data['P99'].append(p99)
            elif current_section == 'xattn':
                xattn_data['RPS'].append(rps)
                xattn_data['Average'].append(Average)
                xattn_data['P99'].append(p99)
        except:
            continue
    return vllm_data, xllm_data, xattn_data

# 4. 循环绘图
for i, r_idx in enumerate(row_starts):
    for j, c_idx in enumerate(col_starts):
        ax = axes[i, j]
        title_raw = str(df.iloc[r_idx, c_idx])
        vllm, xllm, xattn = extract_data_segment(df, r_idx, c_idx)

        # 绘制曲线
        if xllm['RPS']:
            ax.plot(xllm['RPS'], xllm['P99'], marker='x', linestyle='--', color='tab:blue', linewidth=1.5, markersize=6)
            ax.plot(xllm['RPS'], xllm['Average'], marker='o', linestyle='-', color='tab:blue', linewidth=1.5, markersize=6)

        if xattn['RPS']:
            ax.plot(xattn['RPS'], xattn['P99'], marker='x', linestyle='--', color='tab:green', linewidth=1.5, markersize=6)
            ax.plot(xattn['RPS'], xattn['Average'], marker='o', linestyle='-', color='tab:green', linewidth=1.5, markersize=6)

        # 绘制 vllm
        if vllm['RPS']:
            vx = vllm['RPS'][0]
            vp99 = vllm['P99'][0]
            vAverage = vllm['Average'][0]

            # # 绿色线条
            # ax.plot([0, vx], [0, vp99], linestyle='--', color='tab:red', linewidth=1.5)
            # ax.plot([0, vx], [0, vAverage], linestyle='-', color='tab:red', linewidth=1.5)

            # vllm 标注 (浅色虚线 + 上方数值)
            text_Average_y = 640
            text_p99_y = 690
            ax.annotate('', xy=(vx, 600), xytext=(vx, text_p99_y - 200),
                       arrowprops=dict(arrowstyle='->', lw=1, color='tab:red'), clip_on=False)
            ax.text(vx - 200, text_p99_y, f'(vLLM) P99: {vp99:.2f}ms', color='tab:red', fontsize=8,
                    ha='left', va='center', clip_on=False)
            ax.text(vx - 200, text_Average_y, f'Average: {vAverage:.2f}ms', color='tab:red', fontsize=8,
                    ha='left', va='center', clip_on=False)

        # 辅助线
        ax.axhline(y=200, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)

        # 交点
        intersections = []
        if xllm['RPS']:
            x_val = find_x_at_y(xllm['RPS'], xllm['P99'], 200)
            if x_val: intersections.append((x_val, 'tab:blue'))
            x_val = find_x_at_y(xllm['RPS'], xllm['Average'], 200)
            if x_val: intersections.append((x_val, 'tab:blue'))
        if xattn['RPS']:
            x_val = find_x_at_y(xattn['RPS'], xattn['P99'], 200)
            if x_val: intersections.append((x_val, 'tab:green'))
            x_val = find_x_at_y(xattn['RPS'], xattn['Average'], 200)
            if x_val: intersections.append((x_val, 'tab:green'))

        intersections.sort(key=lambda x: x[0])
        y_positions = [-75]
        for idx, (x, color) in enumerate(intersections):
            ax.vlines(x=x, ymin=0, ymax=200, colors=color, linestyles='--' if idx % 2 == 0 else '-', alpha=0.8, linewidth=1)
            y_pos = y_positions[idx % len(y_positions)]
            # ax.text(x, y_pos, f'{x:.0f}', color=color, fontsize=9, fontweight='bold', ha='center', va='bottom')

        ax.set_ylim(0, 600)
        ax.set_xlim(0, 21* 1024)
        ax.grid(True, linestyle=':', alpha=0.6)

        # 横轴标题单行显示
        if i == 2:
            ax.set_xlabel('RPS (Requests Per Second)', fontsize=10, labelpad=5)
        if j == 0:
            ax.set_ylabel('Latency (ms)', fontsize=10)
        ax.set_title(title_raw, fontsize=11, fontweight='bold', pad=20)

# 5. 图例
legend_handles = [
    Line2D([0], [0], color='tab:red', linestyle='--', linewidth=1.5, label='vLLM P99'),
    Line2D([0], [0], color='tab:red', linestyle='-', linewidth=1.5, label='vLLM Average'),
    Line2D([0], [0], color='tab:blue', linestyle='--', marker='x', linewidth=1.5, markersize=6, label='xLLM P99'),
    Line2D([0], [0], color='tab:blue', linestyle='-', marker='o', linewidth=1.5, markersize=6, label='xLLM Average'),
    Line2D([0], [0], color='tab:green', linestyle='--', marker='x', linewidth=1.5, markersize=6, label='xGR P99'),
    Line2D([0], [0], color='tab:green', linestyle='-', marker='o', linewidth=1.5, markersize=6, label='xGR Average')
]

fig.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 0.98), ncol=6, fontsize=10, frameon=True)

# 调整布局 (wspace 确保横轴标题不撞车)
plt.subplots_adjust(top=0.9, bottom=0.08, hspace=0.8, wspace=0.3)
plt.tight_layout(rect=[0, 0, 1, 0.93])

#plt.savefig('grid_3x3_final_single_line_label.png', dpi=300)
plt.show()