import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_elliptic_transactions(data_dir: str, causal_graph: bool = True):
    t0 = time.perf_counter()
    feat_path = os.path.join(data_dir, "txs_features.csv")
    cls_path = os.path.join(data_dir, "txs_classes.csv")
    edge_path = os.path.join(data_dir, "txs_edgelist.csv")

    df_feat = pd.read_csv(feat_path)
    df_cls = pd.read_csv(cls_path)

    # First two columns are txId and Time step
    id_col, time_col = df_feat.columns[0], df_feat.columns[1]
    feat_cols = list(df_feat.columns[2:])

    df = df_feat.merge(df_cls, left_on=id_col, right_on=df_cls.columns[0], how="left")
    tx_ids = df[id_col].to_numpy()
    timesteps = df[time_col].to_numpy(dtype=np.int64)
    X_raw = df[feat_cols].fillna(0.0).to_numpy(dtype=np.float64)

    # Elliptic++ classes: 1 = illicit, 2 = licit, 3 (or NaN) = unknown
    cls_vals = pd.to_numeric(df[df_cls.columns[1]], errors="coerce").fillna(3).to_numpy(dtype=np.int64)
    labeled_mask = (cls_vals == 1) | (cls_vals == 2)
    y_all = np.where(cls_vals == 1, 1.0, 0.0)

    if causal_graph and os.path.isfile(edge_path):
        df_edge = pd.read_csv(edge_path)
        id_to_idx = {tid: i for i, tid in enumerate(tx_ids)}
        src = df_edge.iloc[:, 0].map(id_to_idx).dropna().to_numpy(dtype=np.int64)
        dst = df_edge.iloc[:, 1].map(id_to_idx).dropna().to_numpy(dtype=np.int64)
        # Keep only valid mapped edges that satisfy causal ordering t_src <= t_dst
        valid = df_edge.iloc[:, 0].isin(id_to_idx) & df_edge.iloc[:, 1].isin(id_to_idx)
        src = df_edge.loc[valid, df_edge.columns[0]].map(id_to_idx).to_numpy(dtype=np.int64)
        dst = df_edge.loc[valid, df_edge.columns[1]].map(id_to_idx).to_numpy(dtype=np.int64)
        causal_mask = timesteps[src] <= timesteps[dst]
        src_c, dst_c = src[causal_mask], dst[causal_mask]

        n_nodes = len(tx_ids)
        nbr_sum = np.zeros_like(X_raw)
        np.add.at(nbr_sum, dst_c, X_raw[src_c])
        deg = np.zeros(n_nodes, dtype=np.float64)
        np.add.at(deg, dst_c, 1.0)
        nbr_mean = nbr_sum / np.maximum(deg[:, None], 1.0)
        X_full = np.hstack([X_raw, nbr_mean])
    else:
        X_full = X_raw

    # Standardize using ONLY training window (t <= 34) statistics to prevent leakage
    train_stat_mask = labeled_mask & (timesteps <= 34)
    mu = X_full[train_stat_mask].mean(axis=0, keepdims=True)
    sd = X_full[train_stat_mask].std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X_std = (X_full - mu) / sd

    # Causal temporal splits on labeled nodes
    tr_mask = labeled_mask & (timesteps <= 34)
    va_mask = labeled_mask & (timesteps > 34) & (timesteps <= 41)
    te_mask = labeled_mask & (timesteps > 41)

    elapsed = time.perf_counter() - t0
    print(
        f"Loaded Elliptic++ in {elapsed:.2f}s | Total nodes: {len(tx_ids):,} | "
        f"Features: {X_std.shape[1]} | Train (t<=34): {tr_mask.sum():,} | "
        f"Val (35..41): {va_mask.sum():,} | Test (t>41): {te_mask.sum():,}"
    )
    return {
        "X_tr": X_std[tr_mask], "y_tr": y_all[tr_mask], "t_tr": timesteps[tr_mask],
        "X_va": X_std[va_mask], "y_va": y_all[va_mask], "t_va": timesteps[va_mask],
        "X_te": X_std[te_mask], "y_te": y_all[te_mask], "t_te": timesteps[te_mask],
    }


def simulate_top_to_random_schedule(n_markov: int, total_steps: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    w = [0] * n_markov + [1] * n_markov
    rng.shuffle(w)
    f_half = np.empty(total_steps, dtype=np.int64)
    for t in range(total_steps):
        first = w.pop(0)
        w.insert(int(rng.integers(0, 2 * n_markov)), first)
        f_half[t] = sum(w[:n_markov])
    return f_half


def make_mlp(in_dim: int, width: int, dtype: torch.dtype, device: torch.device):
    model = nn.Sequential(
        nn.Linear(in_dim, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, 1),
    ).to(device=device, dtype=dtype)
    return model


def sync_if_cuda(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def compute_metrics(logits: torch.Tensor, y_true: torch.Tensor):
    with torch.no_grad():
        logits_f = logits.float().squeeze(-1)
        y_f = y_true.float()
        probs = torch.sigmoid(logits_f)
        preds = (probs >= 0.5).float()
        acc = float((preds == y_f).float().mean().item() * 100.0)
        tp = float(((preds == 1) & (y_f == 1)).sum().item())
        fp = float(((preds == 1) & (y_f == 0)).sum().item())
        fn = float(((preds == 0) & (y_f == 1)).sum().item())
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12) * 100.0
        conf = torch.maximum(probs, 1.0 - probs)
        correct = (preds == y_f).float()
        bins = torch.linspace(0.5, 1.0, 11, device=conf.device)
        ece = 0.0
        n = len(conf)
        for i in range(10):
            mask = (conf >= bins[i]) & (conf <= bins[i + 1] if i == 9 else conf < bins[i + 1])
            if mask.any():
                ece += (mask.sum().item() / n) * abs(correct[mask].mean().item() - conf[mask].mean().item())
    return acc, f1, ece


def run_single_experiment(
    data, method: str, strategy: str, prec_str: str, device: torch.device,
    epochs: int = 20, batch_size: int = 1024, lr: float = 1e-3, width: int = 128, seed: int = 0
):
    dtype_map = {"fp64": torch.float64, "fp32": torch.float32, "bf16": torch.bfloat16}
    dtype = dtype_map[prec_str]

    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr = torch.tensor(data["X_tr"], dtype=dtype, device=device)
    y_tr = torch.tensor(data["y_tr"], dtype=dtype, device=device)
    X_te = torch.tensor(data["X_te"], dtype=dtype, device=device)
    y_te = torch.tensor(data["y_te"], dtype=dtype, device=device)

    # Class weighting for imbalanced illicit class (~9.8% positive)
    pos_ratio = float(y_tr.float().mean().item())
    pos_weight = torch.tensor([(1.0 - pos_ratio) / max(pos_ratio, 1e-6)], dtype=torch.float32, device=device)

    n_tr, d_in = X_tr.shape
    steps_per_ep = max(1, n_tr // batch_size)
    total_steps = epochs * steps_per_ep

    # Precompute temporal block indices on CPU/GPU for markov and block strategies
    t_tr = data["t_tr"]
    uniq_t = np.unique(t_tr)
    block_pools = [torch.tensor(np.where(t_tr == t)[0], dtype=torch.long, device=device) for t in uniq_t]
    markov_sched = simulate_top_to_random_schedule(n_markov=5, total_steps=total_steps + 1, seed=seed + 101)

    sync_if_cuda(device)
    t_start = time.perf_counter()

    if method == "Newton":
        # Damped Newton on logistic regression head (exact d_in x d_in Hessian)
        w = torch.zeros(d_in, dtype=dtype, device=device)
        step = 0
        final_loss = 0.0
        for _ in range(epochs):
            for _ in range(steps_per_ep):
                step += 1
                if strategy == "uniform":
                    idx = torch.randint(0, n_tr, (batch_size,), device=device)
                elif strategy == "markov":
                    pool = block_pools[int(markov_sched[step - 1]) % len(block_pools)]
                    idx = pool[torch.randint(0, len(pool), (batch_size,), device=device)]
                else:
                    pool = block_pools[int(torch.randint(0, len(block_pools), (1,)).item())]
                    idx = pool[torch.randint(0, len(pool), (batch_size,), device=device)]

                Xb, yb = X_tr[idx], y_tr[idx]
                logits = (Xb @ w).float()
                probs = torch.sigmoid(logits)
                weights = torch.where(yb.float() == 1.0, pos_weight.item(), 1.0)
                grad = (Xb.float().T @ (weights * (probs - yb.float()))) / len(yb)
                r = weights * probs * (1.0 - probs)
                H = (Xb.float().T * r) @ Xb.float() / len(yb) + 1e-3 * torch.eye(d_in, device=device)
                if dtype == torch.bfloat16:
                    # Quantize gradient & Hessian to bf16 before fp32 solve to reflect bf16 conditioning
                    H = H.bfloat16().float()
                    grad = grad.bfloat16().float()
                delta = torch.linalg.solve(H, grad)
                w = (w.float() - lr * 10.0 * delta).to(dtype)
        with torch.no_grad():
            te_logits = X_te @ w
            final_loss = float(F.binary_cross_entropy_with_logits(
                (X_tr @ w).float(), y_tr.float(), pos_weight=pos_weight
            ).item())
        flat_params = w.float().detach().cpu()
    else:
        model = make_mlp(d_in, width, dtype, device)
        if method == "SGD":
            opt = torch.optim.SGD(model.parameters(), lr=lr)
        elif method == "Momentum":
            opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        elif method == "RMSProp":
            opt = torch.optim.RMSprop(model.parameters(), lr=lr)
        elif method == "Adam":
            opt = torch.optim.Adam(model.parameters(), lr=lr)
        elif method == "AdamW":
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        else:
            raise ValueError(f"Unknown method: {method}")

        step = 0
        final_loss = 0.0
        for _ in range(epochs):
            for _ in range(steps_per_ep):
                step += 1
                if strategy == "uniform":
                    idx = torch.randint(0, n_tr, (batch_size,), device=device)
                elif strategy == "markov":
                    pool = block_pools[int(markov_sched[step - 1]) % len(block_pools)]
                    idx = pool[torch.randint(0, len(pool), (batch_size,), device=device)]
                else:
                    pool = block_pools[int(torch.randint(0, len(block_pools), (1,)).item())]
                    idx = pool[torch.randint(0, len(pool), (batch_size,), device=device)]

                opt.zero_grad(set_to_none=True)
                out = model(X_tr[idx]).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(out.float(), y_tr[idx].float(), pos_weight=pos_weight)
                loss.backward()
                opt.step()
                final_loss = float(loss.item())

        with torch.no_grad():
            te_logits = model(X_te)
        flat_params = torch.cat([p.float().detach().reshape(-1) for p in model.parameters()]).cpu()

    sync_if_cuda(device)
    wall_sec = time.perf_counter() - t_start
    acc, f1, ece = compute_metrics(te_logits, y_te)
    return {
        "device": device.type,
        "method": method,
        "strategy": strategy,
        "precision": prec_str,
        "seed": seed,
        "width": width,
        "final_loss": final_loss,
        "test_acc": acc,
        "illicit_f1": f1,
        "ece": ece,
        "wall_sec": wall_sec,
        "params": flat_params,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/ellipticpp")
    parser.add_argument("--out-csv", default="outputs/python/elliptic_gpu_benchmark.csv")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--compare-cpu", action="store_true", help="Also run a matched CPU timing subset")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--width", type=int, default=128)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    data = load_elliptic_transactions(args.data_dir, causal_graph=True)

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)

    print(f"Primary compute device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))

    methods = ["SGD", "Momentum", "RMSProp", "Adam", "AdamW", "Newton"]
    strategies = ["uniform", "markov", "block"]
    precisions = ["fp64", "fp32", "bf16"]

    rows = []
    ref_params = {}
    for method in methods:
        for strat in strategies:
            for prec in precisions:
                res = run_single_experiment(
                    data, method=method, strategy=strat, prec_str=prec, device=dev,
                    epochs=args.epochs, batch_size=args.batch_size, lr=1e-3, width=args.width, seed=0
                )
                key = (method, strat)
                if prec == "fp64":
                    ref_params[key] = res["params"]
                    drift = 0.0
                else:
                    ref = ref_params[key]
                    drift = float(torch.norm(res["params"] - ref) / (torch.norm(ref) + 1e-12))
                res_row = {k: v for k, v in res.items() if k != "params"}
                res_row["drift_vs_fp64"] = drift
                rows.append(res_row)
                print(
                    f"[{res_row['device']:4s}] {method:8s} | {strat:7s} | {prec:4s} | "
                    f"loss={res_row['final_loss']:.4f} | acc={res_row['test_acc']:.2f}% | "
                    f"F1={res_row['illicit_f1']:.2f}% | ECE={res_row['ece']:.4f} | "
                    f"drift={drift:.4f} | {res_row['wall_sec']:.2f}s"
                )

    if args.compare_cpu and dev.type == "cuda":
        print("\nRunning matched CPU timing comparison (fp32, uniform)...")
        cpu_dev = torch.device("cpu")
        for method in methods:
            res_cpu = run_single_experiment(
                data, method=method, strategy="uniform", prec_str="fp32", device=cpu_dev,
                epochs=args.epochs, batch_size=args.batch_size, lr=1e-3, width=args.width, seed=0
            )
            res_row = {k: v for k, v in res_cpu.items() if k != "params"}
            res_row["drift_vs_fp64"] = float("nan")
            rows.append(res_row)
            print(f"[cpu ] {method:8s} | uniform | fp32 | acc={res_row['test_acc']:.2f}% | {res_row['wall_sec']:.2f}s")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(args.out_csv, index=False)
    print(f"\nSaved full benchmark to {args.out_csv} ({len(df_out)} runs).")


if __name__ == "__main__":
    main()