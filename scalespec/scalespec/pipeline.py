import argparse
import json
import os
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .transitions import build_transition_matrix
from .spectral import spectral_diagnostics, validate_spectrum
from .markov_chain import simulate_top_to_random, integrated_autocorr_time, effective_sample_size
from .diagnostics import empirical_stationary_check
from .datasets import generate_temporal_blocks
from .optimization import run_optimizer
from .precision import relative_drift
from .inference import paired_bootstrap_diff
from .models import mlp_forward_loss, graphsage_forward_loss

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

def _eval_preds(X, y_bin, w):
    logits = X @ w
    probs = _sigmoid(logits)
    preds = (logits > 0).astype(int)
    conf = np.maximum(probs, 1.0 - probs)
    acc = float(np.mean(preds == y_bin))
    return preds, conf, acc

def _compute_ece(conf, correct, n_bins=10):
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece, n = 0.0, len(conf)
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf <= bins[i + 1] if i == n_bins - 1 else conf < bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(correct[mask]) - np.mean(conf[mask]))
    return float(ece)

def run_full_pipeline(config_path="config.yaml", out_dir="outputs/python", fig_dir="figures", seed_override=None, lr_override=None):
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    base_seed = cfg["project"].get("seed", 42) if seed_override is None else seed_override
    base_seed = int(np.random.SeedSequence().entropy % (2**31)) if base_seed in ("random", None) else int(base_seed)
    lrs = [float(lr_override)] if lr_override is not None else cfg["optimization"]["learning_rates"]
    lr = lrs[-1]

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs("outputs/figures", exist_ok=True)

    spec_rows, mc_rows = [], []
    for n in cfg["spectral"]["n_values"]:
        P = build_transition_matrix(n)
        diag = spectral_diagnostics(P, n)
        validate_spectrum(np.linalg.eigvals(P), n)
        f_first, f_half = simulate_top_to_random(n, T=4000, seed=base_seed + n)
        diag["tau_int_first"] = integrated_autocorr_time(f_first)
        diag["ess_first"] = effective_sample_size(f_first)
        diag["tau_int_half"] = integrated_autocorr_time(f_half)
        spec_rows.append(diag)
        st = empirical_stationary_check(n, T=15000, seed=base_seed + 10 * n)
        mc_rows.append({**st, "tau_int_first": diag["tau_int_first"], "ess_first": diag["ess_first"], "tau_int_half": diag["tau_int_half"]})

    df_spec = pd.DataFrame(spec_rows)
    df_mc = pd.DataFrame(mc_rows)
    df_spec.to_csv(f"{out_dir}/spectral_results.csv", index=False)
    df_mc.to_csv(f"{out_dir}/markov_chain_results.csv", index=False)

    X, y, blocks = generate_temporal_blocks(seed=base_seed)
    opt_rows = []
    w_ref, _ = run_optimizer(X, y, method="Adam", lr=lr, precision="fp64", seed=base_seed)
    for method in cfg["optimization"]["methods"]:
        for strat in ("uniform", "markov", "block"):
            for prec in cfg["precision"]["modes"]:
                w, hist = run_optimizer(X, y, method=method, lr=lr, strategy=strat, block_ids=blocks, precision=prec, seed=base_seed)
                opt_rows.append({"method": method, "strategy": strat, "precision": prec, "final_loss": hist[-1], "drift_vs_fp64": relative_drift(w, w_ref)})
    df_opt = pd.DataFrame(opt_rows)
    df_opt.to_csv(f"{out_dir}/optimization_results.csv", index=False)
    df_opt[df_opt["precision"].isin(["fp32", "bf16"])].to_csv(f"{out_dir}/precision_results.csv", index=False)

    u_loss = df_opt.loc[df_opt["strategy"] == "uniform", "final_loss"].to_numpy()
    m_loss = df_opt.loc[df_opt["strategy"] == "markov", "final_loss"].to_numpy()
    b_loss = df_opt.loc[df_opt["strategy"] == "block", "final_loss"].to_numpy()
    n_boot, conf = cfg["inference"]["bootstrap_replicates"], cfg["inference"]["confidence_level"]
    boot_rows = [
        {"comparison": "uniform_vs_markov", **paired_bootstrap_diff(u_loss, m_loss, n_boot=n_boot, conf=conf, seed=base_seed)},
        {"comparison": "markov_vs_block", **paired_bootstrap_diff(m_loss, b_loss, n_boot=n_boot, conf=conf, seed=base_seed + 1)},
        {"comparison": "uniform_vs_block", **paired_bootstrap_diff(u_loss, b_loss, n_boot=n_boot, conf=conf, seed=base_seed + 2)},
    ]
    pd.DataFrame(boot_rows).to_csv(f"{out_dir}/bootstrap_summary.csv", index=False)

    nn_rows = [{"width": w, "mlp_loss": mlp_forward_loss(X, y, w, seed=base_seed), "graphsage_loss": graphsage_forward_loss(X, y, blocks, w, seed=base_seed)} for w in cfg["models"]["hidden_widths"]]
    pd.DataFrame(nn_rows).to_csv(f"{out_dir}/models_summary.csv", index=False)

    # Extended temporal-block benchmark (threshold sweep, multi-seed accuracy, error confidence CDF)
    X_tr, y_tr, blk_tr = generate_temporal_blocks(n_samples=480, n_features=6, n_blocks=4, seed=base_seed)
    X_va, y_va, _ = generate_temporal_blocks(n_samples=240, n_features=6, n_blocks=4, seed=base_seed + 100)
    X_te, y_te, blk_te = generate_temporal_blocks(n_samples=400, n_features=6, n_blocks=4, seed=base_seed + 200)
    y_va_bin, y_te_bin = (y_va > 0).astype(int), (y_te > 0).astype(int)

    w_base = np.random.default_rng(base_seed).normal(scale=0.1, size=X_tr.shape[1])
    preds_base, conf_base, acc_base = _eval_preds(X_te, y_te_bin, w_base)
    ece_base = _compute_ece(conf_base, (preds_base == y_te_bin).astype(float))
    err_conf_base = float(np.mean(conf_base[preds_base != y_te_bin])) if np.any(preds_base != y_te_bin) else 0.0

    taus = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    strategies = ("uniform", "markov", "block")
    strat_labels = {"uniform": "Uniform", "markov": "Markov", "block": "Block"}
    models_strat = {s: run_optimizer(X_tr, y_tr, method="Adam", lr=lr, epochs=15, strategy=s, block_ids=blk_tr, precision="fp64", seed=base_seed)[0] for s in strategies}

    t1_rows = []
    for tau in taus:
        row = {"tau": tau}
        for s in strategies:
            pv, cv, _ = _eval_preds(X_va, y_va_bin, models_strat[s])
            mask = cv >= tau
            kept = int(np.sum(mask))
            row[f"{s}_kept"] = kept
            row[f"{s}_frac"] = kept / len(y_va_bin)
            row[f"{s}_acc"] = float(np.mean(pv[mask] == y_va_bin[mask]) * 100.0) if kept > 0 else np.nan
        t1_rows.append(row)
    df_t1 = pd.DataFrame(t1_rows)
    df_t1.to_csv(f"{out_dir}/threshold_quality_summary.csv", index=False)

    w_ref_bm, _ = run_optimizer(X_tr, y_tr, method="Adam", lr=lr, epochs=15, strategy="uniform", block_ids=blk_tr, precision="fp64", seed=0)
    t2_rows = [{
        "method": "Untrained base", "strategy": "--", "precision": "fp64", "seed": base_seed,
        "final_loss": np.nan, "drift_vs_fp64": np.nan, "test_acc": acc_base * 100.0,
        "fixed": 0, "broken": 0, "n_errors": int(np.sum(preds_base != y_te_bin)),
        "err_conf": err_conf_base, "n_conf_99": int(np.sum(conf_base >= 0.99)), "ece": ece_base,
    }]
    for method in cfg["optimization"]["methods"]:
        for strat in strategies:
            for prec in cfg["precision"]["modes"]:
                for s in (0, 1, 2):
                    w, hist = run_optimizer(X_tr, y_tr, method=method, lr=lr, epochs=15, strategy=strat, block_ids=blk_tr, precision=prec, seed=s)
                    pt, ct, at = _eval_preds(X_te, y_te_bin, w)
                    wmask = pt != y_te_bin
                    t2_rows.append({
                        "method": method, "strategy": strat, "precision": prec, "seed": s,
                        "final_loss": hist[-1], "drift_vs_fp64": relative_drift(w, w_ref_bm),
                        "test_acc": at * 100.0,
                        "fixed": int(np.sum((preds_base != y_te_bin) & (pt == y_te_bin))),
                        "broken": int(np.sum((preds_base == y_te_bin) & (pt != y_te_bin))),
                        "n_errors": int(np.sum(wmask)),
                        "err_conf": float(np.mean(ct[wmask])) if np.any(wmask) else 0.0,
                        "n_conf_99": int(np.sum(ct >= 0.99)),
                        "ece": _compute_ece(ct, (pt == y_te_bin).astype(float)),
                    })
    df_t2 = pd.DataFrame(t2_rows)
    df_t2.to_csv(f"{out_dir}/full_benchmark_results.csv", index=False)

    with open(f"{out_dir}/experiment_metadata.json", "w", encoding="utf-8") as fh:
        json.dump({"language": "python", "package": "scalespec", "seed": base_seed, "lr": lr, "n_values": cfg["spectral"]["n_values"]}, fh, indent=2)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(df_spec["n"], df_spec["spectral_gap"], marker="o", label="Spectral Gap 1/n")
    ax.set_xlabel("Half-length n"); ax.set_ylabel("Spectral Gap")
    ax.set_title(f"Exact Spectral Gap Scaling (seed={base_seed}, lr={lr})")
    ax.grid(True, alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(f"{fig_dir}/spectral_scaling.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(df_spec["n"], df_spec["relaxation_time"], "k--", marker="s", label="Theoretical Relaxation Time (n)")
    ax.plot(df_spec["n"], df_spec["tau_int_first"], marker="o", label="Empirical tau_int (f_first)")
    ax.plot(df_spec["n"], df_spec["tau_int_half"], marker="^", label="Empirical tau_int (f_half)")
    ax.set_xlabel("Half-length n"); ax.set_ylabel("Autocorrelation / Relaxation Scale")
    ax.set_title(f"Empirical Mixing vs. Theoretical Relaxation Time (seed={base_seed})")
    ax.grid(True, alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(f"{fig_dir}/tau_vs_relaxation.png", dpi=150); plt.close(fig)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    c1 = {"uniform": "#2b6cb0", "markov": "#dd6b20", "block": "#c53030"}
    s1 = {"uniform": "-", "markov": "-", "block": "--"}
    m1 = {"uniform": "o", "markov": "s", "block": "^"}
    idx_09 = taus.index(0.9)
    for strat in strategies:
        fr, ac = df_t1[f"{strat}_frac"].to_numpy(), df_t1[f"{strat}_acc"].to_numpy()
        ax.plot(fr, ac, linestyle=s1[strat], marker=m1[strat], markersize=4.5, color=c1[strat], linewidth=2.0, label=f"{strat_labels[strat]} sampling")
        ax.plot(fr[idx_09], ac[idx_09], marker="o", markersize=10, fillstyle="none", markeredgewidth=1.8, color="black")
    ax.invert_xaxis()
    ax.set_xlabel("Fraction of validation samples kept"); ax.set_ylabel("Sign-prediction accuracy (%)")
    ax.grid(True, alpha=0.25); ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    uf, ua = df_t1.loc[idx_09, "uniform_frac"], df_t1.loc[idx_09, "uniform_acc"]
    bf, ba = df_t1.loc[idx_09, "block_frac"], df_t1.loc[idx_09, "block_acc"]
    ax.text(0.36, 0.38, f"Circled, $\\tau=0.9$:\nUniform: {uf*100:.0f}% kept, {ua:.1f}% acc\nBlock: {bf*100:.0f}% kept, {ba:.1f}% acc",
            transform=ax.transAxes, va="center", ha="left", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9))
    for idx_t, lbl_t in [(0, r"$\tau=0$"), (2, r"$\tau=0.7$"), (4, r"$\tau=0.9$"), (6, r"$\tau=0.99$")]:
        ax.annotate(lbl_t, (df_t1.loc[idx_t, "uniform_frac"], df_t1.loc[idx_t, "uniform_acc"]),
                    xytext=(0, -14 if idx_t > 0 else 8), textcoords="offset points", ha="center", fontsize=7.5, color="#333333")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_threshold_tradeoff.png", dpi=200); plt.close(fig)

    sub_f2 = df_t2[(df_t2["strategy"] == "uniform") & (df_t2["precision"] == "fp64") & (df_t2["method"] != "Untrained base")]
    methods = cfg["optimization"]["methods"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    bar_cols = ["#4a5568", "#2b6cb0", "#319795", "#38a169", "#805ad5", "#dd6b20"]
    means = [sub_f2[sub_f2["method"] == m]["test_acc"].mean() for m in methods]
    stds = [sub_f2[sub_f2["method"] == m]["test_acc"].std(ddof=1) for m in methods]
    xp = np.arange(len(methods))
    ax.bar(xp, means, width=0.58, color=bar_cols[:len(methods)], alpha=0.88)
    for i, m in enumerate(methods):
        pts = sub_f2[sub_f2["method"] == m]["test_acc"].to_numpy()
        ax.scatter(np.full_like(pts, xp[i]) + np.linspace(-0.08, 0.08, len(pts)), pts, color="black", s=18, zorder=4)
        ax.text(xp[i], max(pts) + 1.2, f"{means[i]:.1f} ± {stds[i]:.1f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(acc_base * 100.0, color="#4a5568", linestyle="--", linewidth=1.3, label=f"Untrained baseline ({acc_base*100:.1f}%)")
    ax.set_xticks(xp); ax.set_xticklabels(methods); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(35, 105)
    ax.grid(True, axis="y", alpha=0.25); ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_optimizer_accuracy.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    blks = np.sort(np.unique(blk_te))
    xb, bw = np.arange(len(blks)), 0.24
    bc = {"uniform": "#2b6cb0", "markov": "#dd6b20", "block": "#38a169"}
    for j, strat in enumerate(strategies):
        baccs = [_eval_preds(X_te[blk_te == b], y_te_bin[blk_te == b], models_strat[strat])[2] * 100.0 for b in blks]
        ax.bar(xb + (j - 1) * bw, baccs, width=bw, color=bc[strat], label=strat_labels[strat])
    ax.set_xticks(xb); ax.set_xticklabels([f"Block {b}\n(n={int(np.sum(blk_te == b))})" for b in blks])
    ax.set_xlabel("Temporal block"); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(0, 108)
    ax.grid(True, axis="y", alpha=0.25); ax.legend(frameon=True, ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_block_accuracy.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    cdf_cfgs = [
        ("Untrained base", w_base, "#718096", "-"),
        ("SGD (uniform, fp64)", run_optimizer(X_tr, y_tr, method="SGD", lr=lr, epochs=15, strategy="uniform", block_ids=blk_tr, precision="fp64", seed=0)[0], "#2b6cb0", "-"),
        ("Adam (uniform, fp64)", run_optimizer(X_tr, y_tr, method="Adam", lr=lr, epochs=15, strategy="uniform", block_ids=blk_tr, precision="fp64", seed=0)[0], "#319795", "--"),
        ("Adam (block, bf16)", run_optimizer(X_tr, y_tr, method="Adam", lr=lr, epochs=15, strategy="block", block_ids=blk_tr, precision="bf16", seed=0)[0], "#dd6b20", "-"),
        ("Momentum (uniform, fp64)", run_optimizer(X_tr, y_tr, method="Momentum", lr=lr, epochs=15, strategy="uniform", block_ids=blk_tr, precision="fp64", seed=0)[0], "#38a169", "-"),
    ]
    for lbl, wv, col, ls in cdf_cfgs:
        pc, cc, _ = _eval_preds(X_te, y_te_bin, wv)
        ec = np.sort(cc[pc != y_te_bin])
        if len(ec) > 0:
            ax.step(ec, np.arange(1, len(ec) + 1) / len(ec) * 100.0, where="post", color=col, linestyle=ls, linewidth=1.8, label=f"{lbl} (n={len(ec)})")
    ax.set_xlabel("Confidence $c(x)$ on wrong predictions"); ax.set_ylabel("Cumulative % of errors")
    ax.set_xlim(0.5, 1.0); ax.set_ylim(0, 102); ax.grid(True, alpha=0.25); ax.legend(frameon=True, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_error_confidence_cdf.png", dpi=200); plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()
    run_full_pipeline(config_path=args.config, seed_override=args.seed, lr_override=args.lr)

if __name__ == "__main__":
    main()
