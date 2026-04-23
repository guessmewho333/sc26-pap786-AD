import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Set global font
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# Data
data = {
    'beamsize': [128, 256, 512, 128, 256, 512, 128, 256, 512, 128, 256, 512],
    'request_num': [1, 1, 1, 4, 4, 4, 1, 1, 1, 4, 4, 4],
    'prompt_len': [1024, 1024, 1024, 1024, 1024, 1024, 2048, 2048, 2048, 2048, 2048, 2048],
    'xAttention_time': [72.661, 103.102, 157.643, 173.144, 290.826, 515.75, 108.062, 167.283, 269.325, 298.306, 513.75, 929.638],
    'paged_attention_time': [277.705, 487.33, 938.759, 938.418, 1810.477, 3621.512, 465.349, 862.697, 1667.214, 1682.813, 3235.985, 6499.61],
    'X_tflops': [0.9235885, 1.301795581, 1.702806062, 1.550359562, 1.84602103, 2.081903682, 1.242043716, 1.604678634, 1.993394271, 1.799732194, 2.090008417, 2.310021372],
    'P_tflops': [0.241655224, 0.275414458, 0.285947145, 0.286051052, 0.296535616, 0.296489926, 0.288423802, 0.311158444, 0.322016797, 0.319031831, 0.331812979, 0.330401924],
    'X_mem_util': [0.344, 0.393, 0.47, 0.478, 0.512, 0.542, 0.381, 0.414, 0.473, 0.482, 0.502, 0.521],
    'P_mem_util': [0.872, 0.918, 0.924, 0.923, 0.938, 0.938, 0.913, 0.954, 0.954, 0.954, 0.965, 0.965]
}

df = pd.DataFrame(data)

# Common setup
x = np.arange(len(df))
width = 0.35

def format_xaxis(ax):
    ax.set_xticks(x)
    ax.set_xticklabels(df['beamsize'], rotation=0, fontsize=9)
    ax.set_xlabel('Beam Width', fontsize=10)

    # Add group labels
    # BS labels (Inner)
    y_bs = -0.16 # Adjusted for single plot layout

    bs_groups = [
        (1, 'BS=1', 0, 2),
        (4, 'BS=4', 3, 5),
        (7, 'BS=1', 6, 8),
        (10, 'BS=4', 9, 11)
    ]

    for center, label, start, end in bs_groups:
        ax.text(center, y_bs, label, ha='center', va='center', transform=ax.get_xaxis_transform(), fontsize=9,
                bbox=dict(facecolor='white', edgecolor='none', pad=2))
        ax.plot([start-0.3, end+0.3], [y_bs+0.005, y_bs+0.005], transform=ax.get_xaxis_transform(),
                color='black', linewidth=1, clip_on=False, zorder=0)

    # L labels (Outer)
    y_l = -0.24 # Adjusted for single plot layout

    l_groups = [
        (2.5, 'L=1024', 0, 5),
        (8.5, 'L=2048', 6, 11)
    ]

    for center, label, start, end in l_groups:
        ax.text(center, y_l, label, ha='center', va='center', transform=ax.get_xaxis_transform(), fontsize=9,
                bbox=dict(facecolor='white', edgecolor='none', pad=2))
        ax.plot([start-0.3, end+0.3], [y_l+0.005, y_l+0.005], transform=ax.get_xaxis_transform(),
                color='black', linewidth=1, clip_on=False, zorder=0)

    # Separator lines
    for i in [2.5, 5.5, 8.5]:
        ax.axvline(x=i, color='gray', linestyle='--', alpha=0.2)

# --- Figure 1: Latency ---
def plot_latency():
    fig, ax = plt.subplots(figsize=(6, 4)) # Adjusted size for single plot
    
    ax.bar(x - width/2, df['paged_attention_time'], width, label='PagedAttention', color='#4c72b0', alpha=0.8)
    ax.bar(x + width/2, df['xAttention_time'], width, label='xAttention', color='#dd8452', alpha=0.8)
    
    ax.set_ylabel('Latency (μs)', fontsize=15)
    format_xaxis(ax)
    ax.set_ylim([0, 7000])
    ax.legend(loc='upper left', fontsize=15)
    ax.grid(axis='y', alpha=0.3)
    # ax.text(0.5, -0.35, '(1) Kernel Latency', transform=ax.transAxes, ha='center', va='top', fontsize=12)
    
    plt.tight_layout()
    # Manual adjustment to make room for x-axis labels
    plt.subplots_adjust(bottom=0.25) 
    plt.savefig('kernel_latency.png', dpi=300, bbox_inches='tight')
    plt.show()

# --- Figure 2: Computation Utilization ---
def plot_throughput():
    fig, ax = plt.subplots(figsize=(6, 4))
    
    ax.bar(x - width/2, df['P_tflops'], width, label='PagedAttention', color='#4c72b0', alpha=0.8)
    ax.bar(x + width/2, df['X_tflops'], width, label='xAttention', color='#dd8452', alpha=0.8)
    
    ax.set_ylabel('Effective TFLOPS', fontsize=15)
    format_xaxis(ax)
    ax.set_ylim([0, 2.5])
    ax.legend(loc='upper left', fontsize=15)
    ax.grid(axis='y', alpha=0.3)
    # ax.text(0.5, -0.35, '(2) Computational Throughput', transform=ax.transAxes, ha='center', va='top', fontsize=12)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25)
    plt.savefig('computational_throughput.png', dpi=300, bbox_inches='tight')
    plt.show()

# --- Figure 3: Memory Utilization ---
def plot_memory():
    fig, ax = plt.subplots(figsize=(6, 4))
    
    ax.bar(x - width/2, df['P_mem_util'] * 100, width, label='PagedAttention', color='#4c72b0', alpha=0.8)
    ax.bar(x + width/2, df['X_mem_util'] * 100, width, label='xAttention', color='#dd8452', alpha=0.8)
    
    ax.set_ylabel('Memory Pipeline Busy (%)', fontsize=15)
    format_xaxis(ax)
    ax.set_ylim([0, 103])
    ax.legend(loc='upper left', fontsize=15)
    ax.grid(axis='y', alpha=0.3)
    # ax.text(0.5, -0.35, '(3) Memory Access Overhead', transform=ax.transAxes, ha='center', va='top', fontsize=12)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25)
    plt.savefig('memory_overhead.png', dpi=300, bbox_inches='tight')
    plt.show()

# Execute plots
if __name__ == "__main__":
    print("Generating Figure 1...")
    plot_latency()
    print("Generating Figure 2...")
    plot_throughput()
    print("Generating Figure 3...")
    plot_memory()