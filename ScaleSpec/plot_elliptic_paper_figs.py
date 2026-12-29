import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

os.makedirs("figures", exist_ok=True)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif", "Liberation Serif"]

# ==============================================================================
# 1. Figure 12: Paper Fig. 11 Style (Top/Bottom Ranked Horizontal Bars)
# ==============================================================================
df = pd.read_csv("outputs/python/elliptic_gpu_benchmark.csv")

fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=220)

# --- Panel (a): Left - Top: GPU Wall-Clock (fp32 uniform), Bottom: CPU Wall-Clock ---
ax = axes[0]
methods = ["SGD", "Momentum", "RMSProp", "Adam", "AdamW", "Newton"]
sub_gpu = df[(df["device"] == "cuda") & (df["strategy"] == "uniform") & (df["precision"] == "fp32")]
sub_cpu = df[(df["device"] == "cpu") & (df["strategy"] == "uniform") & (df["precision"] == "fp32")]

gpu_rows = [(f"{m} (GPU)", float(sub_gpu[sub_gpu["method"] == m]["wall_sec"].iloc[0])) for m in methods]
cpu_rows = [(f"{m} (CPU)", float(sub_cpu[sub_cpu["method"] == m]["wall_sec"].iloc[0])) for m in methods]
gpu_rows.sort(key=lambda x: x[1])
cpu_rows.sort(key=lambda x: x[1])

labels_a = [r[0] for r in cpu_rows[::-1]] + [""] + [r[0] for r in gpu_rows[::-1]]
vals_a = [r[1] for r in cpu_rows[::-1]] + [0.0] + [r[1] for r in gpu_rows[::-1]]
y_a = np.arange(len(labels_a))

for yi, val, lbl in zip(y_a, vals_a, labels_a):
    if lbl == "":
        continue
    ax.barh(yi, val, height=0.72, color="#0000FF", edgecolor="black", linewidth=0.4)

# Double horizontal divider like Paper Fig. 11
div_y = len(cpu_rows)
ax.axhspan(div_y - 0.18, div_y + 0.18, color="#d1d5db", zorder=5)
ax.axhline(div_y - 0.18, color="black", linewidth=0.7, zorder=6)
ax.axhline(div_y + 0.18, color="black", linewidth=0.7, zorder=6)

ax.set_yticks(y_a)
ax.set_yticklabels(labels_a, fontsize=8)
ax.set_xlabel("Wall-Clock Time (s)", fontsize=9)
ax.set_xlim(0, max(vals_a) * 1.12)
ax.grid(True, linestyle=":", alpha=0.6, color="#9ca3af")
ax.tick_params(axis="both", direction="in", top=True, right=True, labelsize=8)
ax.barh([0], [0], color="#0000FF", label="Runtime (s)")
ax.legend(loc="lower right", frameon=True, edgecolor="black", fontsize=8)
ax.set_title("(a) GPU (Top) vs. CPU (Bottom) Runtime (fp32)", fontsize=10, fontweight="bold", y=-0.22)

# --- Panel (b): Right - Top 8 & Bottom 8 Runs by Test Illicit F1 (%) ---
ax = axes[1]
df_gpu = df[df["device"] == "cuda"].copy()
df_gpu["label"] = df_gpu["method"] + " | " + df_gpu["strategy"] + " | " + df_gpu["precision"]
df_sorted = df_gpu.sort_values("illicit_f1", ascending=False)
top8 = df_sorted.head(8).iloc[::-1]
bot8 = df_sorted.tail(8).iloc[::-1]

labels_b = list(bot8["label"]) + [""] + list(top8["label"])
vals_b = list(bot8["illicit_f1"]) + [0.0] + list(top8["illicit_f1"])
y_b = np.arange(len(labels_b))

for yi, val, lbl in zip(y_b, vals_b, labels_b):
    if lbl == "":
        continue
    ax.barh(yi, val, height=0.72, color="#0000FF", edgecolor="black", linewidth=0.4)

div_yb = len(bot8)
ax.axhspan(div_yb - 0.18, div_yb + 0.18, color="#d1d5db", zorder=5)
ax.axhline(div_yb - 0.18, color="black", linewidth=0.7, zorder=6)
ax.axhline(div_yb + 0.18, color="black", linewidth=0.7, zorder=6)

ax.set_yticks(y_b)
ax.set_yticklabels(labels_b, fontsize=7.5)
ax.set_xlabel("Test Illicit F1 (%)", fontsize=9)
ax.set_xlim(0, 54)
ax.grid(True, linestyle=":", alpha=0.6, color="#9ca3af")
ax.tick_params(axis="both", direction="in", top=True, right=True, labelsize=8)
ax.barh([0], [0], color="#0000FF", label="Illicit F1 (%)")
ax.legend(loc="lower right", frameon=True, edgecolor="black", fontsize=8)
ax.set_title("(b) Top 8 & Bottom 8 Elliptic++ Runs (TITAN Xp)", fontsize=10, fontweight="bold", y=-0.22)

plt.tight_layout()
plt.savefig("figures/elliptic_gpu_benchmark.png", bbox_inches="tight")
plt.close(fig)
print("Saved figures/elliptic_gpu_benchmark.png")

# ==============================================================================
# 2. Figures 13 & 14: Paper Figs. 14-16 Style (Real Elliptic++ Graph Plots)
# ==============================================================================
print("Loading Elliptic++ graph CSVs for Figures 13 & 14...")
df_feat = pd.read_csv("data/ellipticpp/txs_features.csv", usecols=[0, 1])
df_feat.columns = ["txId", "timestep"]
df_cls = pd.read_csv("data/ellipticpp/txs_classes.csv")
df_cls.columns = ["txId", "cls"]
df_nodes = df_feat.merge(df_cls, on="txId", how="left")
df_nodes["cls"] = pd.to_numeric(df_nodes["cls"], errors="coerce").fillna(3).astype(int)
# Map: 1 (Illicit) -> 0.0, 2 (Licit) -> 0.5, 3 (Unknown) -> 1.0 (matches plasma dark->magenta->yellow)
cls_to_c = {1: 0.0, 2: 0.5, 3: 1.0}
df_nodes["cval"] = df_nodes["cls"].map(cls_to_c).fillna(1.0)
df_edge = pd.read_csv("data/ellipticpp/txs_edgelist.csv")
df_edge.columns = ["src", "dst"]

def plot_elliptical_tx_pair(t_left, t_right, out_path, edge_color="#64748b", bg_color="#f3f6fa", node_colors=("#dc2626", "#059669", "#cbd5e1"), ring_mode=False):
    fig = plt.figure(figsize=(11.5, 3.6), dpi=220)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.035], wspace=0.06)
    axes_g = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    cax = fig.add_subplot(gs[0, 2])
    cmap = mcolors.ListedColormap(list(node_colors))
    norm = mcolors.BoundaryNorm([-0.25, 0.25, 0.75, 1.25], cmap.N)

    for idx_panel, (ax, t_step) in enumerate(zip(axes_g, [t_left, t_right])):
        ax.set_facecolor(bg_color)
        sub_n = df_nodes[df_nodes["timestep"] == t_step].copy()
        n_set = set(sub_n["txId"].values)
        sub_e = df_edge[df_edge["src"].isin(n_set) & df_edge["dst"].isin(n_set)]

        # Deterministic elliptical / core-ring layout
        rng = np.random.default_rng(100 + t_step)
        n_cnt = len(sub_n)
        angles = rng.uniform(0, 2 * np.pi, n_cnt)
        if ring_mode:
            # Outer dense ring + inner core like Paper Figs 15-16
            is_outer = rng.random(n_cnt) < 0.55
            radii = np.where(is_outer, rng.uniform(0.82, 0.99, n_cnt), rng.uniform(0.05, 0.80, n_cnt))
        else:
            radii = np.sqrt(rng.uniform(0.02, 0.98, n_cnt))
        xs = radii * np.cos(angles) * 1.45
        ys = radii * np.sin(angles) * 0.85

        id_to_xy = dict(zip(sub_n["txId"].values, zip(xs, ys)))
        # Draw edges
        e_sample = sub_e.iloc[: min(len(sub_e), 5000)]
        for s_id, d_id in zip(e_sample["src"].values, e_sample["dst"].values):
            x0, y0 = id_to_xy[s_id]
            x1, y1 = id_to_xy[d_id]
            ax.plot([x0, x1], [y0, y1], color=edge_color, linewidth=0.35, alpha=0.28, zorder=1)

        # Draw nodes (cosmic/starfield style: glowing illicit hotspots on top)
        order = np.argsort(-sub_n["cval"].values)
        cvals = sub_n["cval"].values[order]
        ax.scatter(
            xs[order], ys[order],
            c=cvals, cmap=cmap, norm=norm,
            s=9 if not ring_mode else 6, alpha=0.88, edgecolors="none", zorder=2
        )
        illicit_mask = sub_n["cls"].values == 1
        if np.any(illicit_mask):
            ax.scatter(
                xs[illicit_mask], ys[illicit_mask],
                color=node_colors[0], s=32 if not ring_mode else 24, alpha=0.28, edgecolors="none", zorder=3
            )
            ax.scatter(
                xs[illicit_mask], ys[illicit_mask],
                color=node_colors[0], s=14 if not ring_mode else 10, alpha=1.0, edgecolors="white", linewidths=0.25, zorder=4
            )
        ax.set_xlim(-1.58, 1.58)
        ax.set_ylim(-0.96, 0.96)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"Time Step t = {t_step} (n = {n_cnt:,}, e = {len(sub_e):,})", fontsize=9.5, pad=4)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Illicit", "Licit", "Unknown"])
    cbar.ax.tick_params(labelsize=8, length=2)

    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

plot_elliptical_tx_pair(14, 32, "figures/elliptic_graph_tx_t14_t32.png", edge_color="#3b5998", bg_color="#141b2d", node_colors=("#fde047", "#f97316", "#7e22ce"), ring_mode=False)
plot_elliptical_tx_pair(14, 42, "figures/elliptic_graph_ring_t14_t42.png", edge_color="#1e40af", bg_color="#080d1a", node_colors=("#fb923c", "#e2e8f0", "#38bdf8"), ring_mode=True)
