import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


#plt.rcParams['font.size'] = 16
# 1. 设置全局字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# 2. 准备数据
# 根据您上传的文件内容手动创建 DataFrame
# 也可以用 pd.read_csv 读取，这里为了演示方便直接展示处理后的数据结构
data = [
    {'Beam Width': 128, 'Framework': 'xLLM', 'Memory': 18.33},
    {'Beam Width': 128, 'Framework': 'xGR',  'Memory': 9.54},
    {'Beam Width': 256, 'Framework': 'xLLM', 'Memory': 27.79},
    {'Beam Width': 256, 'Framework': 'xGR',  'Memory': 9.98},
    {'Beam Width': 512, 'Framework': 'xLLM', 'Memory': 46.26},
    {'Beam Width': 512, 'Framework': 'xGR',  'Memory': 10.56},
]
df_plot = pd.DataFrame(data)

# 3. 绘图设置
sns.set_theme(style="whitegrid")


plt.figure(figsize=(5, 3))

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# 绘制柱状图
ax = sns.barplot(data=df_plot, x='Beam Width', y='Memory', hue='Framework')

# --- 修改位置：然后再设置字体，这样才能生效 ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']



# --- 设置黑色实线边框 (沿用之前的风格) ---
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_edgecolor('black')
    spine.set_linewidth(1)
# -------------------------------------

# 设置标题和标签
#plt.title('Memory Usage Comparison')
plt.xlabel('Beam Width', fontsize=15)
plt.ylabel('Memory Usage (GB)', fontsize=15)
plt.legend(title=None, loc='upper left', fontsize=15)

# 设置图例 (左上角，无标题)
#plt.legend(title=None, loc='upper left')

# # (可选) 在柱子上显示数值
# for p in ax.patches:
#     height = p.get_height()
#     if height > 0: # 避免空柱子报错
#         ax.text(p.get_x() + p.get_width() / 2., height + 0.5,
#                 f'{height:.1f} GB',
#                 ha='center', va='bottom', fontsize=9, color='black')

# 设置Y轴上限，留出一点空间
plt.ylim(top=df_plot['Memory'].max() * 1.2)

plt.tight_layout()
plt.show()