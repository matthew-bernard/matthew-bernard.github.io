# scalespec & scalespecR

**Scalable Optimization Across Spectral Regimes of Top-to-Random Shuffles**

A dual-language computational framework (`scalespec` in Python and `scalespecR` in R) linking exact spectral diagnostics of top-to-random shuffles on unlabeled balanced binary words (\(\gamma_n = 1/n\), \(\tau_{\mathrm{rel}} = n\)) to stochastic minibatch sampling (`uniform`, `markov`, `block`), gradient variance, optimization solvers (`GD`, `SGD`, `Momentum`, `RMSProp`, `Adam`, `AdamW`, `Newton`), numerical precision (`fp64`, `fp32`, simulated `bf16`), and the real **Elliptic++** Bitcoin temporal graph benchmark.

## Project Deliverables

| File | Description |
| :--- | :--- |
| [Matthew_Bernard.mp4](Matthew_Bernard.mp4) | Project video presentation (Stat 243 Fall 2026) |
| [scalespec-paper.pdf](scalespec-paper.pdf) | Rendered ICML-formatted manuscript PDF (source: `scalespec-paper.qmd`) |
| [slides.pdf](slides.pdf) | Presentation deck PDF (exported from `slides.html` via `export_pdf.sh`) |
| [slides.html](slides.html) | Standalone HTML slides (click-to-flip dark/light Elliptic++ graph figures) |

## Key Findings

- **Exact spectral parity:** Mirrored `scalespec` (Python) and `scalespecR` (R) implementations agree to machine precision (\(\max \Delta = 8.41 \times 10^{-15}\)), with eigensolver residuals ≤ 4.17 × 10⁻¹⁵ and theoretical spectrum errors ≤ 1.43 × 10⁻¹³ for \(n \in \{2, 3, 4, 5\}\).
- **Real Elliptic++ GPU vs. CPU benchmark (NVIDIA TITAN Xp, 60 runs):** On `203,769` transaction nodes (`364` causal features; temporal splits t ≤ 34 train, 35–41 val, t > 41 test), TITAN Xp achieves **4.7×–7.0×** wall-clock speedup over CPU in `fp32`/`uniform` (`AdamW`: `1.40s` vs. `9.47s`, **6.8×**; `RMSProp`: `1.41s` vs. `9.88s`, **7.0×**).
- **Non-stationary sampling reversal:** Unlike stationary synthetic blocks where `markov` slightly beats `uniform` (`0.2037` vs. `0.2176` SGD loss), slow-mixing `markov` scheduling overfits individual timesteps on Elliptic++ (`0.00%–19.43%` illicit F1), whereas cross-time `uniform`/`block` sampling reaches **45.70%–47.60% F1** and **0.0222–0.0316 ECE** (`AdamW | uniform | fp32`: **96.41%** acc., **47.60%** F1).
- **`bf16` curvature cliff:** `fp32` tracks `fp64` closely for first-order adaptive solvers, whereas 7-bit mantissa quantization in `bf16` destabilizes `Newton`'s 364 × 364 Hessian, causing divergence (`loss = 18.3298`) and parameter drift of `2.25e6`.

## Quick Start

1. **Bootstrap the environment and run the default pipeline (`seed=42`):**
   ```bash
   bash bootstrap.sh
   ```
   This provisions `scalespec` and `scalespecR`, runs `pytest` and R unit tests, verifies cross-language parity, generates figures, injects results, and renders `scalespec-paper.pdf` and `scalespec-slides.{html,pdf}`.

2. **Re-run the pipeline without regenerating source files:**
   ```bash
   ./run_pipeline.sh
   ```

3. **Run the Elliptic++ GPU vs. CPU benchmark and generate figures (requires local `data/ellipticpp/` CSVs):**
   ```bash
   python3 run_elliptic_gpu.py --data-dir data/ellipticpp --compare-cpu
   python3 plot_elliptic_paper_figs.py
   ```

4. **Render the paper and slides directly (prose/layout edits only):**
   ```bash
   quarto render scalespec-paper.qmd --to pdf
   quarto render scalespec-slides.qmd
   ```

## Testing Parameter Changes Safely

When experimenting with new hyperparameters (`--seed` or `--lr`), target a separate `.qmd` copy so `scalespec-paper.qmd` stays untouched:

```bash
cp scalespec-paper.qmd scalespec-paper-run2.qmd
./run_pipeline.sh --qmd scalespec-paper-run2.qmd --seed random --lr 0.005
```

- `inject_results.py` only updates the automated block between `% SCALESPEC_BENCHMARK_START` and `% SCALESPEC_BENCHMARK_END` inside the target `--qmd` file.
- Changing `--seed` or `--lr` regenerates both CSV summaries (`outputs/python/`, `outputs/r/`) and plots (`figures/`).

## CLI Options (`run_pipeline.sh`)

| Flag | Description | Example |
| :--- | :--- | :--- |
| `--qmd <file>` | Target Quarto manuscript for result injection and PDF rendering (default: `scalespec-paper.qmd`) | `--qmd scalespec-paper-run2.qmd` |
| `--seed <int\|random>` | Override `project.seed` in `config.yaml` (`42` by default, or `random` for entropy-based seed) | `--seed random` |
| `--lr <float>` | Override learning rate across optimizer benchmarks | `--lr 0.005` |

## Repository Layout

```text
├── pyproject.toml                  # Python package configuration (scalespec)
├── config.yaml                     # Shared experimental dimensions and hyperparameters
├── _quarto.yml                     # Quarto project & post-render PDF export configuration
├── bootstrap.sh                    # Provisioning script for Python/R packages and tests
├── run_pipeline.sh                 # End-to-end execution, validation, and Quarto render
├── validate_cross_lang.py          # Cross-language spectral parity verification
├── inject_results.py               # Injects verified LaTeX tables/figures into target .qmd
├── run_elliptic_gpu.py             # Elliptic++ GPU vs. CPU 60-run benchmark script
├── plot_elliptic_paper_figs.py     # Generates Elliptic++ benchmark & graph topology figures
├── export_pdf.sh                   # Exports slides.html to slides.pdf
├── scalespec-paper.qmd             # Primary Quarto research manuscript
├── scalespec-paper.tex             # Generated LaTeX source
├── scalespec-paper.pdf             # Rendered ICML-formatted manuscript PDF
├── scalespec-slides.qmd            # Reveal.js presentation source
├── slides.html           # Interactive HTML slide deck
├── slides.pdf            # Exported PDF slide deck
├── Matthew_Bernard.mp4             # Recorded project presentation video
├── references.bib                  # BibTeX bibliography
├── icml2026-template.tex           # Quarto LaTeX template
├── icml2026.sty                    # ICML 2026 LaTeX style file
├── icml2026.bst                    # ICML 2026 BibTeX style file
├── diagnostics.csv                 # Inline manuscript figure diagnostics
├── scalespec/                      # Python package
│   ├── __init__.py
│   ├── states.py                   # Balanced binary-word enumeration
│   ├── transitions.py              # Top-to-random transition matrix construction
│   ├── spectral.py                 # Exact eigenvalues, multiplicities, spectral gap
│   ├── markov_chain.py             # Trajectory simulation, ACF, tau_int, ESS
│   ├── sampling.py                 # Uniform, Markov, and block minibatch samplers
│   ├── block_weights.py            # Block-weighted/stratified estimators
│   ├── optimization.py             # GD, SGD, Momentum, RMSProp, Adam, AdamW, Newton
│   ├── precision.py                # fp64, fp32, and simulated bf16 drift metrics
│   ├── diagnostics.py              # Summary statistics and empirical stationarity
│   ├── inference.py                # Paired bootstrap confidence intervals
│   ├── datasets.py                 # Temporal block dataset generators
│   ├── models.py                   # MLP and causal GraphSAGE forward losses
│   └── pipeline.py                 # CLI runner, CSV/JSON export, and plot generation
├── tests/                          # Python unit tests
│   └── test_spectral.py
├── scalespecR/                     # Mirrored R package
│   ├── DESCRIPTION
│   ├── NAMESPACE
│   ├── R/                          # Mirrored R implementations (12 modules)
│   └── tests/                      # R unit & cross-language parity tests (4 files)
├── outputs/                        # Standardized pipeline artifacts
│   ├── python/                     # 8 CSVs + experiment_metadata.json
│   ├── r/                          # 3 CSVs + experiment_metadata.json
│   ├── validation/                 # Cross-language comparison CSV + summary JSON
│   └── figures/                    # Synced copy of all generated PDF/PNG figures
└── figures/                        # Primary generated PDF and PNG figures
    ├── network_partition.{pdf,png}
    ├── spectral_gap.{pdf,png}
    ├── autocorrelation.{pdf,png}
    ├── scaling_regime.{pdf,png}
    ├── trajectories_bars.{pdf,png}
    ├── spectral_scaling.png
    ├── tau_vs_relaxation.png
    ├── fig_threshold_tradeoff.png
    ├── fig_optimizer_accuracy.png
    ├── fig_block_accuracy.png
    ├── fig_error_confidence_cdf.png
    ├── elliptic_gpu_benchmark.png
    ├── elliptic_graph_tx_t14_t32{,_light}.png
    └── elliptic_graph_ring_t14_t42{,_light}.png
```

## Notes on Dataset & Reproducibility

- Raw Elliptic++ CSV files are excluded from Git via `.gitignore` (`data/`). When CSVs are absent, the core `scalespec`/`scalespecR` pipeline falls back cleanly to the deterministic synthetic temporal-block benchmark.
- AI assistance was used to help scaffold code, automation scripts, and formatting pipelines; analysis, interpretation, and the recorded presentation are my own work.
