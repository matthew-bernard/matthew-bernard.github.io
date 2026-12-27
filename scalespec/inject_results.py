import os
import re
import sys
import pandas as pd

qmd = sys.argv[1] if len(sys.argv) > 1 else "scalespec-paper.qmd"
if not os.path.isfile(qmd):
    print(f"{qmd} not found; skipping Quarto injection.")
    raise SystemExit(0)

if os.path.isfile("references.bib"):
    with open("references.bib", "r", encoding="utf-8") as fh:
        bib = fh.read()
    if "robbins1951stochastic" not in bib:
        robbins = """
@article{robbins1951stochastic,
  author  = {Robbins, Herbert and Monro, Sutton},
  title   = {A stochastic approximation method},
  journal = {The Annals of Mathematical Statistics},
  volume  = {22},
  number  = {3},
  pages   = {400--407},
  year    = {1951}
}
"""
        with open("references.bib", "a", encoding="utf-8") as fh:
            fh.write(robbins)

t1 = pd.read_csv("outputs/python/threshold_quality_summary.csv")
t2 = pd.read_csv("outputs/python/full_benchmark_results.csv")

t1_lines = [
    "```{=latex}",
    r"\begin{table}[t]",
    r"\centering",
    r"\small",
    r"\setlength{\tabcolsep}{4.5pt}",
    r"\caption{Sign-prediction quality as a function of the confidence threshold $\tau$: validation samples kept ($n=240$ total) and accuracy of predictions across \texttt{uniform}, \texttt{markov}, and \texttt{block} sampling (\texttt{Adam}, \texttt{fp64}).}",
    r"\label{tab:threshold-quality}",
    r"\begin{tabular}{rrrrrrr}",
    r"\toprule",
    r"& \multicolumn{2}{c}{Uniform} & \multicolumn{2}{c}{Markov} & \multicolumn{2}{c}{Block} \\",
    r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
    r"$\tau$ & Kept & Acc. & Kept & Acc. & Kept & Acc. \\",
    r"\midrule",
]
for _, r in t1.iterrows():
    t1_lines.append(f"{r['tau']:g} & {int(r['uniform_kept'])} & {r['uniform_acc']:.1f}\\% & {int(r['markov_kept'])} & {r['markov_acc']:.1f}\\% & {int(r['block_kept'])} & {r['block_acc']:.1f}\\% \\\\")
t1_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", "```"])

base_row = t2[t2["method"] == "Untrained base"].iloc[0]
sel_rows = []
for m in ["SGD", "Momentum", "RMSProp", "Adam", "AdamW", "Newton"]:
    sel_rows.append(t2[(t2["method"] == m) & (t2["seed"] == 0) & (
        ((t2["strategy"] == "uniform") & (t2["precision"] == "fp64")) |
        ((t2["strategy"] == "markov") & (t2["precision"] == "fp64")) |
        ((t2["strategy"] == "block") & (t2["precision"] == "bf16"))
    )])
    if m == "Adam":
        sel_rows.append(t2[(t2["method"] == "Adam") & (t2["strategy"] == "uniform") & (t2["precision"] == "fp64") & (t2["seed"].isin([1, 2]))])
df_t2_sel = pd.concat(sel_rows, ignore_index=True)

t2_lines = [
    "```{=latex}",
    r"\begin{table*}[t]",
    r"\centering",
    r"\small",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{lllrrrrrrr}",
    r"\toprule",
    r"Method & Strategy & Precision & Seed & Final loss & Drift vs.\ \texttt{fp64} & Test acc. & Fixed / broken & $c(x)$ on errors & ECE \\",
    r"\midrule",
    f"Untrained base & -- & \\texttt{{fp64}} & {int(base_row['seed'])} & -- & -- & {base_row['test_acc']:.1f}\\% & -- & {base_row['err_conf']:.3f} & {base_row['ece']:.3f} \\\\",
    r"\midrule",
]
for _, r in df_t2_sel.iterrows():
    t2_lines.append(
        f"{r['method']} & \\texttt{{{r['strategy']}}} & \\texttt{{{r['precision']}}} & {int(r['seed'])} & "
        f"{r['final_loss']:.4f} & {r['drift_vs_fp64']:.4f} & {r['test_acc']:.1f}\\% & "
        f"{int(r['fixed'])} / {int(r['broken'])} & {r['err_conf']:.3f} & {r['ece']:.3f} \\\\"
    )
t2_lines.extend([
    r"\bottomrule", r"\end{tabular}%", r"}",
    r"\caption{Multi-parameter optimization and calibration benchmark on held-out temporal blocks ($n=400$ test samples).}",
    r"\label{tab:full-benchmark}", r"\end{table*}", "```"
])

def latex_fig(path, caption, label):
    return "\n".join([
        "```{=latex}",
        r"\begin{figure}[t]",
        r"\centering",
        f"\\includegraphics[width=\\columnwidth]{{{path}}}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{figure}",
        "```",
    ])

section_block = "\n".join([
    "```{=latex}",
    "% SCALESPEC_BENCHMARK_START",
    "```",
    "",
    "### Confidence-Thresholded Quality, Multi-Seed Accuracy, and Error Calibration",
    "",
    r"To complement the spectral and bootstrap summaries, we evaluate predictive accuracy, confidence calibration, and precision sensitivity across confidence thresholds $\tau \in [0, 0.99]$, optimizers, and temporal blocks. Figure \ref{fig:threshold-tradeoff} and Table \ref{tab:threshold-quality} show the coverage--accuracy trade-off as $\tau$ increases, Figure \ref{fig:optimizer-accuracy} compares three-seed test accuracy across all six optimizers against the untrained baseline, Figure \ref{fig:block-accuracy} breaks down test accuracy across the four temporal blocks (`Block 0` through `Block 3`), Figure \ref{fig:error-confidence-cdf} plots the cumulative distribution of error confidence $c(x)$ on misclassified test samples, and Table \ref{tab:full-benchmark} consolidates loss, precision drift, accuracy, and ECE across methods, sampling regimes, and numerical precisions.",
    "",
    "\n".join(t1_lines),
    "",
    "\n".join(t2_lines),
    "",
    latex_fig("figures/fig_threshold_tradeoff.png", r"Sign-prediction accuracy against the fraction of validation samples kept as confidence threshold $\tau$ increases from $0$ (left) to $0.99$ (right) across uniform, Markov, and block sampling.", "fig:threshold-tradeoff"),
    "",
    latex_fig("figures/fig_optimizer_accuracy.png", r"Test accuracy across optimization methods over three seeds (\texttt{fp64}, \texttt{uniform} sampling), with individual seed markers and the dashed untrained baseline.", "fig:optimizer-accuracy"),
    "",
    latex_fig("figures/fig_block_accuracy.png", r"Test accuracy across the four held-out temporal blocks (\texttt{Block 0}--\texttt{Block 3}, $n=100$ each) under \texttt{uniform}, \texttt{markov}, and \texttt{block} sampling (\texttt{Adam}, \texttt{fp64}).", "fig:block-accuracy"),
    "",
    latex_fig("figures/fig_error_confidence_cdf.png", r"Cumulative distribution of confidence $c(x)$ on misclassified test samples ($n$ = number of errors). Curves further to the left indicate less overconfident errors.", "fig:error-confidence-cdf"),
    "",
    "```{=latex}",
    "% SCALESPEC_BENCHMARK_END",
    "```",
])

with open(qmd, "r", encoding="utf-8") as fh:
    txt = fh.read()

# 1. Deduplicate if the entire manuscript was accidentally concatenated more than once
intro_matches = [m.start() for m in re.finditer(r"---\s*\ntitle:", txt)]
if len(intro_matches) > 1:
    txt = txt[:intro_matches[1]].rstrip() + "\n"

# 2. Remove any legacy SCALESPEC_RESULTS_START/END blocks (raw or HTML-escaped)
for start_tok, end_tok in [
    ("<" + "!-- SCALESPEC_RESULTS_START --" + ">", "<" + "!-- SCALESPEC_RESULTS_END --" + ">"),
    ("&lt;!-- SCALESPEC_RESULTS_START --&gt;", "&lt;!-- SCALESPEC_RESULTS_END --&gt;"),
]:
    while start_tok in txt:
        pre = txt.split(start_tok, 1)[0]
        rest = txt.split(start_tok, 1)[1]
        post = rest.split(end_tok, 1)[1] if end_tok in rest else ""
        txt = pre.rstrip() + "\n" + post.lstrip()

# 2b. Remove any stray Markdown figure-attribute leftovers or un-fenced benchmark section
txt = re.sub(r"(?m)^\{#fig-[^}]+\}\s*\n?", "", txt)

# 3. Remove any previous SCALESPEC_BENCHMARK block before re-inserting cleanly
bm_start = "```{=latex}\n% SCALESPEC_BENCHMARK_START\n```"
bm_end = "```{=latex}\n% SCALESPEC_BENCHMARK_END\n```"
while bm_start in txt:
    pre = txt.split(bm_start, 1)[0]
    rest = txt.split(bm_start, 1)[1]
    post = rest.split(bm_end, 1)[1] if bm_end in rest else ""
    txt = pre.rstrip() + "\n" + post.lstrip()

# 4. Insert cleanly after tab:verified-boot if present, otherwise at the end
anchor = r"\label{tab:verified-boot}"
idx = txt.find(anchor)
if idx != -1:
    end_block = txt.find("```", idx)
    if end_block != -1:
        pos = end_block + 3
        txt = txt[:pos].rstrip() + "\n\n" + section_block + "\n\n" + txt[pos:].lstrip()
    else:
        txt = txt.rstrip() + "\n\n" + section_block + "\n"
else:
    txt = txt.rstrip() + "\n\n" + section_block + "\n"

with open(qmd, "w", encoding="utf-8") as fh:
    fh.write(txt)
print(f"Updated {qmd} cleanly.")
