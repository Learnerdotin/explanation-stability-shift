# Explanation Stability Under Distribution Shift

Code and results for the paper **"How Stable Are Feature Explanations Under Distribution Shift? A Controlled Benchmark on Tabular Data"** ([Author name], 2026). [Paper link or arXiv ID]

Practitioners often monitor feature-importance explanations to audit deployed models, assuming that a change in explanations signals harmful data shift. This repository tests that assumption. It measures how much permutation-importance rankings change under four synthetic shifts, compared with matched no-shift controls, and sets that change beside the accuracy loss.

## Main findings

Averaged over eight datasets and four model families (mean, 95% CI across datasets):

| Shift | Accuracy drop | Explanation change beyond control |
|---|---|---|
| Concept | 0.050 ± 0.021 | 0.061 ± 0.031 |
| Feature noise | 0.041 ± 0.024 | 0.261 ± 0.131 |
| Label prior | 0.021 ± 0.019 | 0.147 ± 0.064 |
| Covariate | −0.012 ± 0.036 | 0.185 ± 0.071 |

Concept shift and feature noise cost about the same accuracy, yet noise changed explanations more in all eight datasets. See the paper for the controls, tests and limitations.

## Repository contents

| File | Purpose |
|---|---|
| `benchmark.py` | Runs the experiment and writes `results.csv` |
| `analysis3.py` | Statistics by model and shift, relation to accuracy loss (tables printed and saved as CSV) |
| `final_analysis.py` | Key figure, robustness checks, final tables |
| `visualize.py` | Supporting figures (heatmap, severity, scatter, box plot) |
| `results/` | Final results file, tables and figures used in the paper |
| `requirements.txt` | Python dependencies |

## Quick start

Requires Python 3.10 or newer (tested with Python 3.13.5, scikit-learn 1.6.1, pandas 2.2.3).

```bash
git clone https://github.com/[username]/[repository].git
cd [repository]
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce the paper

An internet connection is needed the first time, to download six datasets from OpenML.

```bash
python benchmark.py        # runs the full experiment, about [X hours] on a laptop CPU; writes results.csv
python analysis3.py        # model comparisons and the accuracy versus explanation analysis
python final_analysis.py   # key figure, robustness checks, final tables
python visualize.py        # supporting figures
```

To skip the long run, copy `results/results.csv` (5,760 rows) to the repository root and start from the second command. The scripts read and write files in the folder they are run from.

## Design in brief

- **Datasets (8):** breast cancer and wine (scikit-learn); credit-g, diabetes, blood-transfusion-service-center, banknote-authentication, ilpd and phoneme (OpenML, version 1). Phoneme is subsampled to 1,500 rows.
- **Models (4):** logistic regression, random forest, histogram gradient boosting, a one-hidden-layer neural network.
- **Shifts (4):** covariate, feature noise, label prior and concept shift, each at severities 0.5, 1.0 and 2.0.
- **Controls (2):** `none` (same rows, new permutation seed) and `resample` (uniform resampling of the test rows). Covariate and label-prior shift are compared with `resample`; noise and concept shift with `none`.
- **Explanation:** global permutation importance (10 repeats, accuracy score). Stability is the Spearman correlation between baseline and shifted importance vectors.
- **Excess instability:** control Spearman minus shifted Spearman.
- **Seeds:** 0 to 9. Baseline and shifted importances use different permutation seeds.

## Output columns of `results.csv`

`dataset, seed, model, shift, severity, base_acc, shifted_acc, acc_drop, spearman, kendall, cosine, topk`

An empty `spearman` means the correlation was undefined because an importance vector was constant (2.1% of rows).

## Limitations

Synthetic shifts, one explainer (permutation importance), eight datasets, and three datasets with only four or five features. Details are in the paper.

## Citation

If you use this code, please cite the paper and this repository (see `CITATION.cff`).

## License

MIT. See `LICENSE`.

## Contact

[Author name], [email or institutional page]
