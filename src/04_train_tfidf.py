"""Huấn luyện baseline TF-IDF + Logistic Regression và đánh giá validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "preprocessed"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tfidf"


def load_split(path: Path, split_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {path}. Hãy chạy src/03_preprocessing.py trước."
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
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train = load_split(args.data_dir / "train.csv", "train")
    validation = load_split(args.data_dir / "validation.csv", "validation")

    # Pipeline đảm bảo vectorizer chỉ được fit trên train và được dùng nhất quán
    # khi biến đổi validation hoặc văn bản mới.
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
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    C=2.0,
                    random_state=args.seed,
                ),
            ),
        ]
    )

    print("Đang fit TF-IDF và Logistic Regression trên train...")
    pipeline.fit(train["text"].astype(str), train["label"])

    y_true = validation["label"]
    y_pred = pipeline.predict(validation["text"].astype(str))
    scam_column = list(pipeline.named_steps["classifier"].classes_).index(1)
    scam_probability = pipeline.predict_proba(validation["text"].astype(str))[:, scam_column]

    metrics = {
        "model": "TF-IDF + Logistic Regression",
        "threshold": 0.5,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "tfidf": {
            "ngram_range": [1, 2],
            "sublinear_tf": True,
            "min_df": 2,
            "lowercase": True,
        },
        "logistic_regression": {
            "max_iter": 2000,
            "class_weight": "balanced",
            "C": 2.0,
            "random_state": args.seed,
        },
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_scam": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_scam": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_scam": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix_labels_0_1": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["legitimate", "scam"],
            output_dict=True,
            zero_division=0,
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "tfidf_logistic_regression.joblib"
    metrics_path = args.output_dir / "validation_metrics.json"
    predictions_path = args.output_dir / "validation_predictions.csv"
    joblib.dump(pipeline, model_path)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    predictions = pd.DataFrame(
        {
            "id": validation["id"] if "id" in validation.columns else validation.index,
            "label_true": y_true.to_numpy(),
            "label_pred": y_pred,
            "probability_scam": scam_probability,
        }
    )
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")

    print("\nValidation metrics (scam là lớp dương):")
    print(f"Accuracy:       {metrics['accuracy']:.4f}")
    print(f"Precision scam: {metrics['precision_scam']:.4f}")
    print(f"Recall scam:    {metrics['recall_scam']:.4f}")
    print(f"F1 scam:        {metrics['f1_scam']:.4f}")
    print(f"Confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix_labels_0_1']}")
    print("\nĐã lưu:")
    print(f"- Pipeline: {model_path}")
    print(f"- Metrics: {metrics_path}")
    print(f"- Dự đoán validation: {predictions_path}")
    print("Tập test chưa được sử dụng.")


if __name__ == "__main__":
    main()
