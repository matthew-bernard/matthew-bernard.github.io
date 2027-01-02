# Statistical & ML research

papers, preprints, data outputs, and code across statistical and machine learning methods.

## Live Site
Visit the live site here: [https://matthew-bernard.github.io/](https://matthew-bernard.github.io/)

## Featured Work

- **[Scalable Optimization Across Spectral Regimes of Top-to-Random Shuffles](https://github.com/matthew-bernard/ScaleSpec/blob/main/paper.pdf)** (December 16, 2026)

  A dual-language (Python & R) spectral optimization method integrating spectral analysis, Markov dependence-aware sampling, stochastic gradient estimation, adaptive optimization, and empirical validation for scalable learning on temporal graphs, demonstrated through synthetic benchmarks and real-world temporal networks, including Elliptic++.

- **[Spectrum of the Top-to-Random Chain on Two-Coloured Words](https://matthew-bernard.github.io/TRS-Spectrum-2026-11-10/)** (November 10, 2026)  
  *A note based on discussions with Professor Steven N. Evans, analyzing the spectral properties, diagonalization, and multiplicities of the chain.*

- **[Spectral Degeneracies of a Top-to-Random Shuffle on Balanced Binary Words](https://matthew-bernard.github.io/TRS-Spectrum-2026-11-03/)** (November 3, 2026)  
  *A note based on discussions with Professor Steven N. Evans, covering initial explorations and investigations into top-to-random shuffles on balanced binary words.*

## Repository Structure

- `index.qmd` / `index.html`: Main landing page for the site.
- [ScaleSpec](https://github.com/matthew-bernard/ScaleSpec) ([Pages](https://matthew-bernard.github.io/ScaleSpec/)): Standalone repository for project files, `paper.pdf`, and `slides.html`.
- [TRS-Spectrum-2026-11-10](https://github.com/matthew-bernard/TRS-Spectrum-2026-11-10) ([Pages](https://matthew-bernard.github.io/TRS-Spectrum-2026-11-10/)): Standalone repository for the November 10 note, PDF, source code, and rendered HTML.
- [TRS-Spectrum-2026-11-03](https://github.com/matthew-bernard/TRS-Spectrum-2026-11-03) ([Pages](https://matthew-bernard.github.io/TRS-Spectrum-2026-11-03/)): Standalone repository for the November 3 note, PDF, figures, and rendered HTML.

## Build Requirements

The site is built using [Quarto](https://quarto.org/) and Python (with `numpy`, `networkx`, `matplotlib`). To re-render the homepage only, run `quarto render index.qmd`.
