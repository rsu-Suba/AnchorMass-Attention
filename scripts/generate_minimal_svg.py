import os
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("AnchorMass/figures_svg", exist_ok=True)

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Helvetica', 'Arial']
plt.rcParams['figure.facecolor'] = '#ffffff'
plt.rcParams['axes.facecolor'] = '#ffffff'
plt.rcParams['axes.edgecolor'] = '#e5e7eb'
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['grid.color'] = '#f3f4f6'
plt.rcParams['grid.linestyle'] = '-'
plt.rcParams['grid.linewidth'] = 1.0

COLOR_AM = '#2563eb'
COLOR_STD = '#9ca3af'
COLOR_TEXT = '#1f2937'
COLOR_MUTED = '#6b7280'

def apply_minimal_style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=13, fontweight='bold', color=COLOR_TEXT, pad=16, loc='left')
    ax.set_xlabel(xlabel, fontsize=10, fontweight='bold', color=COLOR_MUTED, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=10, fontweight='bold', color=COLOR_MUTED, labelpad=8)
    ax.tick_params(colors=COLOR_MUTED, labelsize=9, length=0)
す
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#e5e7eb')
    ax.spines['bottom'].set_color('#e5e7eb')
    ax.grid(axis='y', alpha=1.0)
    ax.set_axisbelow(True)

fig, ax = plt.subplots(figsize=(6, 3.8), dpi=200)
x_labels = ["4K", "8K", "16K", "32K", "64K", "128K", "256K"]
x = np.arange(len(x_labels))
std_kv = [168, 336, 672, 1344, 2689, 5377, 10752]
am_kv = [36, 67, 131, 258, 258.58, 258.58, 258.58]

ax.plot(x, std_kv, marker='o', markersize=4, linewidth=2, color=COLOR_STD, label='Standard-150M')
ax.plot(x, am_kv, marker='o', markersize=5, linewidth=2.5, color=COLOR_AM, label='AnchorMass-150M')
ax.set_xticks(x)
ax.set_xticklabels(x_labels)
ax.set_yscale('log')

apply_minimal_style(ax, 'KV Cache Size (MiB)', 'Context Length', 'Memory (Log Scale)')
ax.legend(frameon=False, fontsize=9, loc='upper left')

ax.text(6, 280, ' 259 MiB (Flat)', color=COLOR_AM, fontsize=9, fontweight='bold', va='bottom')
ax.text(6, 11000, ' 10.75 GB', color=COLOR_STD, fontsize=9, va='bottom')

plt.tight_layout()
plt.savefig("AnchorMass/figures_svg/fig1_kv_cache.svg", format='svg')
plt.savefig("AnchorMass/figures_svg/fig1_kv_cache.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(6, 3.8), dpi=200)
std_speed = [205.7, 204.3, 202.9, 147.5, 80.5, 38.0, 17.6]
am_speed = [75.7, 75.9, 75.7, 75.2, 75.8, 76.3, 76.6]

ax.plot(x, std_speed, marker='o', markersize=4, linewidth=2, color=COLOR_STD, label='Standard-150M')
ax.plot(x, am_speed, marker='o', markersize=5, linewidth=2.5, color=COLOR_AM, label='AnchorMass-150M')
ax.set_xticks(x)
ax.set_xticklabels(x_labels)

apply_minimal_style(ax, 'Decoding Throughput (tok/s)', 'Context Length', 'Speed (tokens/sec)')
ax.legend(frameon=False, fontsize=9, loc='upper right')

ax.text(6, 78, ' 76.6 tok/s (4.4x)', color=COLOR_AM, fontsize=9, fontweight='bold', va='bottom')
ax.text(6, 18, ' 17.6 tok/s', color=COLOR_STD, fontsize=9, va='bottom')

plt.tight_layout()
plt.savefig("AnchorMass/figures_svg/fig2_decode_speed.svg", format='svg')
plt.savefig("AnchorMass/figures_svg/fig2_decode_speed.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(6, 3.8), dpi=200)
ppl_labels = ["1K", "2K", "4K", "8K", "16K", "32K"]
x_ppl = np.arange(len(ppl_labels))
std_ppl = [26.49, 22.19, 21.67, 28.32, 50.03, 81.08]
am_ppl = [36.91, 17.95, 18.99, 21.47, 25.61, 34.17]

ax.plot(x_ppl, std_ppl, marker='o', markersize=4, linewidth=2, color=COLOR_STD, label='Standard-150M')
ax.plot(x_ppl, am_ppl, marker='o', markersize=5, linewidth=2.5, color=COLOR_AM, label='AnchorMass-150M')
ax.set_xticks(x_ppl)
ax.set_xticklabels(ppl_labels)

apply_minimal_style(ax, 'Long-Context Perplexity (Lower is Better)', 'Context Length', 'Perplexity')
ax.legend(frameon=False, fontsize=9, loc='upper left')

ax.text(5, 34, ' 34.2 PPL', color=COLOR_AM, fontsize=9, fontweight='bold', va='bottom')
ax.text(5, 82, ' 81.1 PPL', color=COLOR_STD, fontsize=9, va='bottom')

plt.tight_layout()
plt.savefig("AnchorMass/figures_svg/fig3_long_ppl.svg", format='svg')
plt.savefig("AnchorMass/figures_svg/fig3_long_ppl.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(6, 3.8), dpi=200)
budgets = ["16x (512 slots)", "32x (256 slots)", "64x (128 slots)"]
x_b = np.arange(len(budgets))
bar_width = 0.35

adaptive = [76.7, 93.3, 70.0]
fifo = [20.0, 20.0, 0.0]

ax.bar(x_b - bar_width/2, adaptive, width=bar_width*0.9, label='AnchorMass (adaptive)', color=COLOR_AM, edgecolor='none', zorder=3)
ax.bar(x_b + bar_width/2, fifo, width=bar_width*0.9, label='FIFO (Sink + Local only)', color=COLOR_STD, edgecolor='none', zorder=3)

ax.set_xticks(x_b)
ax.set_xticklabels(budgets)
ax.set_ylim(0, 105)

apply_minimal_style(ax, 'Passkey Recall under Extreme Budget (%)', 'Cache Compression Ratio', 'Accuracy (%)')
ax.legend(frameon=False, fontsize=9, loc='upper right')

for i, v in enumerate(adaptive):
    ax.text(i - bar_width/2, v + 2, f"{v:.0f}%", ha='center', fontsize=8, fontweight='bold', color=COLOR_AM)

plt.tight_layout()
plt.savefig("AnchorMass/figures_svg/fig4_policy_ablation.svg", format='svg')
plt.savefig("AnchorMass/figures_svg/fig4_policy_ablation.png", dpi=300)
plt.close()

print("SVG & PNG figures generated in AnchorMass/figures_svg/")
