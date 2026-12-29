import json
import os
import pandas as pd
import numpy as np

py_df = pd.read_csv("outputs/python/spectral_results.csv")
r_df = pd.read_csv("outputs/r/spectral_results.csv")
max_diff = float(np.max(np.abs(py_df["spectral_gap"] - r_df["spectral_gap"])))
assert max_diff < 1e-10, f"Cross-language mismatch: {max_diff}"
os.makedirs("outputs/validation", exist_ok=True)
comp = pd.DataFrame({"n": py_df["n"], "py_gap": py_df["spectral_gap"], "r_gap": r_df["spectral_gap"], "abs_diff": np.abs(py_df["spectral_gap"] - r_df["spectral_gap"])})
comp.to_csv("outputs/validation/cross_language_comparison.csv", index=False)
with open("outputs/validation/validation_summary.json", "w", encoding="utf-8") as fh:
    json.dump({"max_spectral_gap_diff": max_diff, "status": "PASS"}, fh, indent=2)
print(f"Cross-language validation PASSED (max diff = {max_diff:.2e})")
