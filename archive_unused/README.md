# archive_unused/

Files moved here during the final repository quality pass (2026-06-13).
These files are not part of the active analysis pipeline and are kept only for traceability.
Do not delete them without checking whether they are referenced anywhere.

---

## old_outputs/

| File | Why archived |
|---|---|
| `dgs_results.json` | Old prototype output from `xai/analysis/dgs.py`. Contains DGS_snr = 0.121 (incorrect formula). Superseded by `outputs/results/json/dgs_final.json` which has the corrected value (DGS_snr = 0.4023) and a full spatial + semantic structure. |
| `pattern_summary.md` | Intermediate Markdown output from an early single-city run of pattern_analysis.py (only aachen). Superseded by the full 4-city CSV at `outputs/results/csv/pattern_analysis.csv`. |
| `semantic_overlap_cityscapes_spatial.csv` | 4-zone spatial proxy results for real Cityscapes images. Produced by an early version of the semantic_overlap pipeline before per-class analysis was available. Not referenced in any current script or report. |
| `semantic_overlap_cityscapes_spatial.json` | JSON summary corresponding to the above CSV. Same reason. |
| `ig_real.npy` | Numpy array: Integrated Gradients attribution map for one real image. Intermediate output from IG development (Step C). Not used in any downstream analysis; the final IG figures (`.png`) are kept in `outputs/figures/02_method_comparison/`. |
| `ig_synthetic.npy` | Same — IG attribution for one synthetic image. |
| `ig_blur_real.npy` | IG attribution with blurred baseline — real image (attempted optimization, Step E.1). |
| `ig_blur_synthetic.npy` | IG attribution with blurred baseline — synthetic image (same). |

---

## Why these are not deleted

- `dgs_results.json` shows the original incorrect DGS_snr value for traceability.
- The `.npy` files document the IG development process.
- If any downstream script unexpectedly breaks, check whether it referenced these paths before the move.
