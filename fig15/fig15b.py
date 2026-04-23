import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# 1. 设置全局字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
# 1. 直接在代码中定义数据
# 这样就不需要读取外部 Excel/CSV 文件了
data = {
    'Input Length': [500, 1000, 2000, 3000],
    'xLLM': [27.83, 28.32, 29.29, 30.25],
    'xGR': [9.94, 10.48, 11.39, 11.97]
}

df = pd.DataFrame(data)

# 2. 转换数据格式 (Melt) 以适配 Seaborn 绘图
df_melted = df.melt(id_vars=['Input Length'], value_vars=['xLLM', 'xGR'], 
                    var_name='Framework', value_name='Memory')

# 3. 绘图设置
plt.figure(figsize=(5, 3))
sns.set_theme(style="whitegrid")

# --- 修改位置：然后再设置字体，这样才能生效 ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# 绘制柱状图
ax = sns.barplot(data=df_melted, x='Input Length', y='Memory', hue='Framework')

# --- 设置黑色实线边框 (沿用之前的风格) ---
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_edgecolor('black')
    spine.set_linewidth(1)
# -------------------------------------

# 设置纵轴上限为 40
plt.ylim(0, 50* 1.1)
# 设置Y轴上限，留出一点空间
#plt.ylim(top=df_plot['Memory'].max() * 1.2)
# # 添加带有 "GB" 的数值标签
# for container in ax.containers:
#     # 格式化数值，保留两位小数并加上 " GB"
#     labels = [f'{h:.1f} GB' for h in container.datavalues]
#     ax.bar_label(container, labels=labels, padding=2, fontsize=10)

# 设置标题和标签
#plt.title('Memory Usage Comparison',fontsize=14)
plt.xlabel('Input Length', fontsize=15)
plt.ylabel('Memory Usage (GB)', fontsize=15)

# 将图例移到左上角
plt.legend(title='', loc='upper left', fontsize=15)

plt.tight_layout()
plt.show()