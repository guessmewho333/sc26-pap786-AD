import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. 设置全局字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# 2. 读取数据
# file_path = 'GPU.xlsx - Sheet1.csv' 
# 注意：请确保文件路径正确
data_path = Path(__file__).with_name("GPU.xlsx")
df_raw = pd.read_excel(data_path, header=None)

# 3. 数据清洗与提取
# 提取 vLLM 数据
df_vllm = df_raw.iloc[4:13, :4].copy()
df_vllm.columns = ['Model', 'BeamSize', 'Average', 'P99']
df_vllm['Framework'] = 'vLLM'

# 提取 xLLM 数据
df_xllm = df_raw.iloc[31:40, :4].copy()
df_xllm.columns = ['Model', 'BeamSize', 'Average', 'P99']
df_xllm['Framework'] = 'xLLM'

# 提取 xGR 数据
df_xgr = df_raw.iloc[17:26, :4].copy()
df_xgr.columns = ['Model', 'BeamSize', 'Average', 'P99']
df_xgr['Framework'] = 'xGR'

framework_order = ['vLLM', 'xLLM', 'xGR']
framework_palette = {
    'vLLM': '#4C72B0',
    'xLLM': '#55A868',
    'xGR': '#DD8452',
}

# 合并数据
df_plot = pd.concat([df_vllm, df_xllm, df_xgr], ignore_index=True)
df_plot['Average'] = pd.to_numeric(df_plot['Average'])
df_plot['P99'] = pd.to_numeric(df_plot['P99'])
df_plot['BeamSize'] = pd.to_numeric(df_plot['BeamSize'])
df_plot['Framework'] = pd.Categorical(df_plot['Framework'], categories=framework_order, ordered=True)
df_plot['Condition'] = df_plot['Model'] + " & " + df_plot['BeamSize'].astype(str)

# 4. 绘图设置
sns.set_theme(style="whitegrid")

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# 创建包含两个子图的画布 (2行1列)，并共享X轴 (sharex=True)
fig, axes = plt.subplots(2, 1, figsize=(6, 7.2), sharex=True)

def style_subplot(ax, metric, show_legend=False):
    # 绘制柱状图
    sns.barplot(
        data=df_plot,
        x='Condition',
        y=metric,
        hue='Framework',
        hue_order=framework_order,
        palette=framework_palette,
        ax=ax,
    )

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    
    # # 添加数值标签
    # for container in ax.containers:
    #     ax.bar_label(container, fmt='%.0f', padding=3, fontsize=9)

    # 设置黑色实线边框
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor('black')
        spine.set_linewidth(1)
    
    # 设置对数坐标和上限
    ax.set_yscale('log')
    max_val = df_plot[metric].max()
    ax.set_ylim(top=max_val * 10) # 设置上限
    
    # 设置标题和Y轴标签
    #ax.set_title(f'{metric} Latency Comparison')
    ax.set_ylabel(f'{metric} Latency (ms)', fontsize=15)
    
    # 图例处理
    if show_legend:
        ax.legend(title='', loc='upper left', fontsize=15)
    else:
        # 移除多余的图例
        if ax.get_legend():
            ax.get_legend().remove()






# --- 绘制第一个子图 (Average) ---
style_subplot(axes[0], 'P99', show_legend=True)
axes[0].set_xlabel('') # 隐藏上方图的X轴标签

# --- 绘制第二个子图 (P99) ---
style_subplot(axes[1], 'Average', show_legend=False)
axes[1].set_xlabel('Model Scale & Beam Width', fontsize=15) # 仅下方图显示X轴标签

# 旋转X轴标签
plt.xticks(rotation=45)
plt.tight_layout()
#plt.subplots_adjust(hspace=0.2)

plt.show()