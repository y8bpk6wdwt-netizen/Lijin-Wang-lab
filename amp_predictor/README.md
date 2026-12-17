# AMP Activity Predictor — binary annotation benchmark v0.1

**Lijin AI Research Lab | computational peptide research portfolio**

An independent, reproducible baseline for classifying existing, publicly annotated peptide sequences as AMP or non-AMP. Despite the project title, this version does not predict measured antimicrobial potency, organism specificity, selectivity or therapeutic efficacy. It does not generate, optimize or rank new peptides.

## Scientific question

How well do global sequence descriptors distinguish established AMP annotations from source non-AMP annotations on a held-out benchmark after a transparent sequence-overlap audit?

## Data provenance

- [AMPlify balanced train/test dataset, version 2](https://doi.org/10.5281/zenodo.7320306); licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by Chenkai Li, René L. Warren and Inanc Birol. Citation: [BMC Research Notes 16, 11 (2023)](https://doi.org/10.1186/s13104-023-06279-1).
- Four FASTA files (3,338 AMP + 3,338 non-AMP training; 835 AMP + 835 non-AMP held-out).
- The exact file checksums were verified against the Zenodo API. See `data/README.md` for attribution. This independent baseline makes no claim to reproduce the source paper's neural model.
- No unpublished lab information or proprietary research is included.

## Method

1. Check sequence alphabet and labels; remove conflicting annotations and exact duplicate sequences (retain held-out rows if duplicated).
2. Keep the published test split untouched. Remove training sequences whose unique contiguous 3-mer sets share Jaccard similarity ≥ 0.65 with any test sequence. This is a **predeclared approximate lexical overlap screen**, not a full sequence alignment, family clustering, or a guarantee of homology independence; the held-out sequences (not their labels) define this exclusion.
3. Transform sequences to length and amino-acid composition descriptors. Standardize using only training observations and fit a fixed logistic-regression baseline; compare against a prior-only dummy model.
4. Report aggregate held-out accuracy, balanced accuracy, F1, MCC, area under the ROC and precision-recall curves (average precision) and confusion matrix in `results/benchmark.json`. No hyperparameter selection or held-out label tuning.

## Actual run

| Metric | Prior-only | Logistic regression |
|---|---:|---:|
| Accuracy | 0.500 | 0.757 |
| AUROC | 0.500 | 0.825 |
| Average precision | 0.500 | 0.830 |
| F1 | 0.000 | 0.752 |
| MCC | 0.000 | 0.514 |

8,346 original sequences; exact duplicates/conflicts/invalid = 0; 652 training observations excluded by overlap screen. Final train/test = 6,024/1,670. Test contains 835 annotations per class. These are retrospective results on one source dataset; no prospective or experimental validation. Non-AMP labels are derived from keyword filtering rather than uniform experimental inactivity measurements.

## Run

From the amp_predictor directory, with Python 3.10 or later:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
pip install -r requirements.txt
python amp_benchmark.py
python -m unittest discover -s tests -v
jupyter lab
```

Open `notebooks/01_amp_annotation_baseline.ipynb`. First run obtains and verifies public files if not already available. An optional annotated CSV with `sequence,label,split` columns can be evaluated with `python amp_benchmark.py --csv path.csv --output other_results` (labels 0/1, splits train/test). Use only data authorized for this independent project.

## Limitations and next scholarly steps

- 3-mer lexical filtering does not establish sequence-family independence. Pre-register sequence alignment or family-based grouped partitioning and report sensitivity to split definition before future model comparison.
- Evaluate annotation bias, negative-label ambiguity and length-related shortcuts on independently labeled public data.
- Compare carefully documented methods, then seek human scientific review. Do not claim MIC prediction, new candidate discovery or therapeutic validation from this benchmark.
- Review attribution, code ownership and institutional policy before further public use.

## Contributions and AI disclosure

This first scaffold, benchmark implementation and tests were created with AI assistance for Lijin Wang's independent training. Human review, ownership decisions and reproducibility confirmation by the researcher are pending. No paper submission or publication is claimed.
