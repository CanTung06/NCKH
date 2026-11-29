"""Huấn luyện Multinomial Naive Bayes với TF-IDF và đánh giá trên validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import config as C


DEFAULT_DATA_DIR = C.PROCESSED_DATA_DIR
DEFAULT_OUTPUT_DIR = C.OUTPUTS_DIR


def load_split(path: Path, split_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {path}. Hãy chạy steps/03_preprocessing.py trước."
        )

    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    missing = {"text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} thiếu cột: {', '.join(sorted(missing))}")
    if df["text"].isna().any() or df["text"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{path.name} có nội dung text thiếu hoặc rỗng.")

    labels = pd.to_numeric(df["label"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(f"{path.name}: label phải gồm 0 (legitimate) và 1 (scam).")
    df["label"] = labels.astype("int64")
    print(f"Đã đọc {split_name}: {len(df):,} dòng")
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--alpha", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.alpha <= 0:
        raise ValueError("alpha phải lớn hơn 0.")

    train = load_split(args.data_dir / "train.csv", "train")
    validation = load_split(args.data_dir / "validation.csv", "validation")

    # TF-IDF tạo feature không âm, phù hợp với giả định của Multinomial Naive Bayes.
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    lowercase=True,
                ),
            ),
            ("classifier", MultinomialNB(alpha=args.alpha)),
        ]
    )

    print("Đang fit TF-IDF và Multinomial Naive Bayes trên train...")
    pipeline.fit(train["text"].astype(str), train["label"])

    y_true = validation["label"]
    validation_text = validation["text"].astype(str)
    class_index = list(pipeline.named_steps["classifier"].classes_).index(1)
    scam_probability = pipeline.predict_proba(validation_text)[:, class_index]
    threshold = 0.5
    y_pred = (scam_probability >= threshold).astype("int64")

    auc_roc = roc_auc_score(y_true, scam_probability)
    pr_auc = average_precision_score(y_true, scam_probability)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0,
    )

    metrics = {
        "model": "TF-IDF + Multinomial Naive Bayes",
        "threshold": threshold,
        "alpha": args.alpha,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "tfidf": {
            "ngram_range": [1, 2],
            "sublinear_tf": True,
            "min_df": 2,
            "lowercase": True,
        },
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_scam": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_scam": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_scam": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "auc_roc": float(auc_roc),
        "pr_auc": float(pr_auc),
        "confusion_matrix_labels_0_1": cm.tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["legitimate", "scam"],
            output_dict=True,
            zero_division=0,
        ),
    }

    model_path = args.output_dir / "models" / "05_tfidf_multinomial_naive_bayes.joblib"
    metrics_path = args.output_dir / "metrics" / "05_validation_metrics.json"
    predictions_path = args.output_dir / "predictions" / "05_validation_predictions.csv"
    report_path = args.output_dir / "tables" / "05_validation_classification_report.txt"
    for output_path in (model_path, metrics_path, predictions_path, report_path):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, model_path)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = (
        f"Classification report | TF-IDF + Multinomial Naive Bayes (validation) "
        f"| threshold={threshold:.8f}\n{report_text}\n"
        "Confusion matrix (rows=true, columns=predicted; Normal, Anomaly):\n"
        "             Normal  Anomaly\n"
        f"Normal      {cm[0, 0]:7d}  {cm[0, 1]:7d}\n"
        f"Anomaly     {cm[1, 0]:7d}  {cm[1, 1]:7d}\n\n"
        f"AUC-ROC: {auc_roc:.4f}\n"
        f"PR-AUC: {pr_auc:.4f}\n"
    )
    report_path.write_text(report, encoding="utf-8")

    predictions = pd.DataFrame(
        {
            "id": validation["id"] if "id" in validation.columns else validation.index,
            "label_true": y_true.to_numpy(),
            "label_pred": y_pred,
            "probability_scam": scam_probability,
        }
    )
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")

    print("\n" + report)
    print("Đã lưu:")
    print(f"- Model: {model_path}")
    print(f"- Metrics: {metrics_path}")
    print(f"- Classification report: {report_path}")
    print(f"- Dự đoán validation: {predictions_path}")


if __name__ == "__main__":
    main()
