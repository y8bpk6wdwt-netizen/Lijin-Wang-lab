# Lijin Wang | Computational Research Portfolio

Independent projects at the intersection of peptide science, computational chemistry, and AI-assisted molecular research.

## Project 01 — AMP annotation classification benchmark

A reproducible baseline using the publicly available AMPlify balanced dataset. The project evaluates historical AMP/non-AMP annotations using length and amino-acid composition descriptors. It does not predict measured potency, generate or optimize peptides, or establish therapeutic efficacy.

| Held-out metric | Logistic regression | Prior-only baseline |
| --- | ---: | ---: |
| AUROC | 0.825 | 0.500 |
| Accuracy | 0.757 | 0.500 |
| F1 | 0.752 | 0.000 |

![Held-out benchmark: prior-only vs logistic regression across four metrics](amp_predictor/results/benchmark.svg)

The archived run started with 8,346 labeled records; 652 training records were excluded by an approximate sequence-overlap screen, leaving 6,024 training and 1,670 held-out records. This screen does not guarantee homologous-family independence.

[Project documentation](amp_predictor/README.md) · [Notebook](amp_predictor/notebooks/01_amp_annotation_baseline.ipynb) · [Aggregate results](amp_predictor/results/benchmark.json) · [Data provenance](amp_predictor/data/README.md)

## Academic portfolio

[Academic website source](docs/index.html). The page is ready for a separate GitHub Pages setup; hosting is not enabled by this repository commit.

## Research integrity

This version is an AI-assisted educational research scaffold with an executed benchmark and passing tests. Independent human reproduction and scientific review are pending. No unpublished laboratory data, raw sequence files, API credentials, private agent workspace, or model weights are published. The data source is attributed under CC BY 4.0. The original dataset is retrieved separately by the benchmark script. No peer-reviewed publication is claimed for this project.
