"""Reproducible aggregate-only binary AMP annotation benchmark (educational use)."""
from __future__ import annotations
import argparse, hashlib, json, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

AA = "ACDEFGHIKLMNPQRSTVWY"
SEED = 42
BASE = "https://zenodo.org/records/7320306/files/"
FILES = {
    "AMPlify_AMP_train_common.fa": (1, "train", "67470a4ac0e0356c2f756ce2831a536d"),
    "AMPlify_AMP_test_common.fa": (1, "test", "9251af687acaa4b55db56a656d8f33bd"),
    "AMPlify_non_AMP_train_balanced.fa": (0, "train", "7652c9ab3b42404d8a037ed22825bd97"),
    "AMPlify_non_AMP_test_balanced.fa": (0, "test", "7dbc53abf6fcd66c0ad64d9e7925b476"),
}
SOURCE = {"title": "Model files and data sets of AMPlify",
          "doi": "10.5281/zenodo.7320306",
          "license": "CC BY 4.0",
          "record": "https://zenodo.org/records/7320306",
          "citation": "Li C, Warren RL, Birol I. BMC Res Notes 16, 11 (2023). doi:10.1186/s13104-023-06279-1"}

def fetch_data(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    for file, (_, _, md5) in FILES.items():
        path = data_dir / file
        if not path.exists():
            with urllib.request.urlopen(BASE + file + "?download=1", timeout=60) as response:
                payload = response.read()
            if hashlib.md5(payload).hexdigest() != md5:
                raise ValueError(f"Wrong source checksum: {file}")
            path.write_bytes(payload)
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise ValueError(f"Wrong source checksum: {file}")

def parse_fasta(path: Path):
    chunks = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if chunks:
                yield "".join(chunks)
            chunks = []
        elif line.strip():
            chunks.append(line.strip())
    if chunks:
        yield "".join(chunks)

def load_public(data_dir: Path):
    fetch_data(data_dir)
    return pd.DataFrame([
        {"sequence": seq, "label": label, "split": split}
        for filename, (label, split, _) in FILES.items()
        for seq in parse_fasta(data_dir / filename)
    ])

def clean(df: pd.DataFrame):
    """Canonicalize, remove invalid and conflicting annotations, favor held-out rows for duplicates."""
    required = {"sequence", "label", "split"}
    if not required.issubset(df):
        raise ValueError(f"Missing columns: {required - set(df)}")
    df = df.copy()
    df["sequence"] = df.sequence.fillna("").astype(str).str.upper().str.strip()
    df["label"] = pd.to_numeric(df.label, errors="coerce")
    if not df["label"].isin([0, 1]).all() or not df["split"].isin(["train", "test"]).all():
        raise ValueError("Use labels 0/1 and split train/test.")
    audit = {"input_rows": len(df)}
    valid = df.sequence.map(lambda s: bool(s) and set(s).issubset(AA))
    audit["invalid_rows_removed"] = int((~valid).sum())
    df = df.loc[valid].copy()
    conflicting = df.groupby("sequence").label.nunique()
    conflicting = conflicting.index[conflicting > 1]
    audit["conflicting_label_rows_removed"] = int(df.sequence.isin(conflicting).sum())
    df = df.loc[~df.sequence.isin(conflicting)]
    audit["exact_cross_split_sequences"] = int((df.groupby("sequence").split.nunique() > 1).sum())
    df = df.assign(_priority=(df.split == "test").astype(int)).sort_values("_priority", ascending=False)
    n = len(df)
    df = df.drop_duplicates(subset=["sequence"]).drop(columns="_priority").reset_index(drop=True)
    audit["duplicate_rows_removed"] = n - len(df)
    return df, audit

def kmers(seq: str):
    return list(set(seq[i:i+3] for i in range(len(seq)-2)))

def purge_similar_train(train: pd.DataFrame, test: pd.DataFrame, cutoff=0.65):
    """Remove train sequences whose unique contiguous 3-mer sets have Jaccard >= cutoff with a test sequence.

    This is an approximate lexical overlap screen, not alignment-based homology clustering.
    Test labels are never used in filtering. Published test composition is preserved.
    """
    vectorizer = CountVectorizer(analyzer=kmers, binary=True, dtype=np.int32)
    all_seqs = pd.concat([train.sequence, test.sequence], ignore_index=True)
    if not any(len(seq) >= 3 for seq in all_seqs):
        return train.copy(), 0
    mat = vectorizer.fit_transform(all_seqs)
    tr, te = mat[:len(train)], mat[len(train):]
    tr_sizes = np.asarray(tr.sum(axis=1)).ravel()
    te_sizes = np.asarray(te.sum(axis=1)).ravel()
    remove = np.zeros(len(train), dtype=bool)
    for start in range(0, len(train), 256):
        stop = min(start + 256, len(train))
        common = (tr[start:stop] @ te.T).tocoo()
        denom = tr_sizes[start:stop][common.row] + te_sizes[common.col] - common.data
        ids = np.unique(common.row[common.data >= cutoff * denom])
        remove[start + ids] = True
    return train.loc[~remove].reset_index(drop=True), int(remove.sum())

def features(sequences):
    """Length and global amino-acid composition. No motif or potency optimization."""
    out = []
    for s in sequences:
        counts = Counter(s)
        out.append([len(s), *[counts[a] / len(s) for a in AA]])
    return np.asarray(out, dtype=float)

def metrics(y, y_pred, p):
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, y_pred)),
        "auroc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=[0, 1]).tolist(),
    }

def run_benchmark(df, source=None):
    cleaned, audit = clean(df)
    train = cleaned.loc[cleaned.split == "train"].reset_index(drop=True)
    test = cleaned.loc[cleaned.split == "test"].reset_index(drop=True)
    audit["train_before_similarity_filter"] = len(train)
    train, removed = purge_similar_train(train, test)
    audit["train_rows_removed_by_3mer_jaccard"] = removed
    audit["jaccard_threshold"] = 0.65
    for name, subset in [("train", train), ("test", test)]:
        audit[name + "_rows"] = len(subset)
        audit[name + "_class_counts"] = {str(int(k)): int(v) for k, v in subset.label.value_counts().sort_index().items()}
        if subset.label.nunique() != 2:
            raise ValueError(f"{name} requires both labels after filtering")
    Xtr, Xte = features(train.sequence), features(test.sequence)
    ytr, yte = train.label.astype(int), test.label.astype(int)
    models = {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, random_state=SEED)),
    }
    scores = {}
    for name, clf in models.items():
        clf.fit(Xtr, ytr)
        scores[name] = metrics(yte, clf.predict(Xte), clf.predict_proba(Xte)[:, 1])
    return {"source": source, "audit": audit, "metrics": scores,
            "limitations": [
                "Binary sequence annotation classification only; labels do not measure activity, potency, selectivity, safety, or therapeutic efficacy.",
                "Source negative labels arise from keyword filtering and are not all experimental inactivity measurements.",
                "3-mer Jaccard screening reduces close lexical overlap but cannot establish family-disjoint homology.",
                "Single retrospective published test split; no tuning, independent prospective or experimental validation.",
                "Do not use model for de novo design, potency enhancement, candidate ranking or clinical decisions."
            ]}

def run(data_dir: Path, output: Path, csv: Path | None = None):
    df = load_public(data_dir) if csv is None else pd.read_csv(csv)
    source = SOURCE if csv is None else {"title": "User-provided CSV"}
    result = run_benchmark(df, source=source)
    output.mkdir(parents=True, exist_ok=True)
    (output / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame({model: {k:v for k,v in values.items() if k != "confusion_matrix"}
                  for model, values in result["metrics"].items()}).T.to_csv(output / "metrics.csv")
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--csv", type=Path, help="Optional annotated CSV with sequence,label,split; no private data by default")
    args = parser.parse_args()
    result = run(args.data_dir, args.output, args.csv)
    print(json.dumps(result, indent=2))
