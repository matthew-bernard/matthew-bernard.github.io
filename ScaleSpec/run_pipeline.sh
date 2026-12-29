#!/usr/bin/env bash
set -euo pipefail

QMD_FILE="paper.qmd"
PY_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --qmd)
            QMD_FILE="$2"
            shift 2
            ;;
        --qmd=*)
            QMD_FILE="${1#*=}"
            shift
            ;;
        *)
            PY_ARGS+=("$1")
            shift
            ;;
    esac
done

echo "============================================================"
echo "  scalespec & scalespecR Unified Reproducibility Pipeline"
echo "============================================================"

echo "[1/5] Installing & testing Python package (scalespec)..."
python3 -m pip install -e . --no-deps --quiet
pytest -q

echo "[2/5] Running Python pipeline..."
python3 -c "import sys; from scalespec.pipeline import main; sys.argv = ['scalespec'] + sys.argv[1:]; main()" "${PY_ARGS[@]}"

echo "[3/5] Installing & running R package (scalespecR)..."
R CMD INSTALL scalespecR --no-multiarch >/dev/null
Rscript -e "library(scalespecR); run_full_pipeline('outputs/r')"
for tf in scalespecR/tests/*.R; do Rscript "$tf"; done

echo "[4/5] Cross-language equivalence check..."
python3 validate_cross_lang.py

if [ -d "data/ellipticpp" ] && [ -f "run_elliptic_gpu.py" ]; then
    echo "[4b/5] Running Elliptic++ GPU vs. CPU benchmark..."
    python3 run_elliptic_gpu.py --data-dir data/ellipticpp --compare-cpu || echo "Warning: Elliptic++ GPU run skipped/failed."
    if [ -f "plot_elliptic_paper_figs.py" ] && [ -f "outputs/python/elliptic_gpu_benchmark.csv" ]; then
        python3 plot_elliptic_paper_figs.py || echo "Warning: Elliptic++ plotting skipped/failed."
    fi
fi

echo "[5/5] Updating & rendering Quarto paper & slides ($QMD_FILE)..."
python3 inject_results.py "$QMD_FILE"
if command -v quarto >/dev/null 2>&1; then
    if [ -f "$QMD_FILE" ]; then
        quarto render "$QMD_FILE" --to pdf
        quarto render "$QMD_FILE" --to html
        echo "Rendered $QMD_FILE -> paper.pdf and index.html successfully."
    fi
    if [ -f "slides.qmd" ]; then
        quarto render slides.qmd
        [ -x "./export_pdf-slides.sh" ] && ./export_pdf-slides.sh
        echo "Rendered slides.html and slides.pdf successfully."
    fi
fi

mkdir -p outputs/figures && cp -f figures/* outputs/figures/ 2>/dev/null || true
echo "Pipeline completed cleanly."
