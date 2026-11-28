"""Làm sạch nhẹ, khử trùng lặp và chia dữ liệu scam SMS.

Mặc định đọc ``data/processed/dataset.csv`` và ghi các kết quả vào
``data/processed/preprocessed/``. Văn bản gốc được chuẩn hóa Unicode NFC,
gộp khoảng trắng; nội dung vẫn giữ dấu, chữ hoa/thường, dấu câu, URL và số.
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "dataset.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "preprocessed"
LABEL_NAMES = {0: "legitimate", 1: "scam"}


def normalize_text(value: object) -> str:
    """Chuẩn hóa văn bản nhẹ, không xóa dấu câu, chữ số, URL hoặc dấu tiếng Việt."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFC", str(value))
    return re.sub(r"\s+", " ", text).strip()


def duplicate_key(value: object) -> str:
    """Tạo khóa trùng lặp không phân biệt chữ hoa/thường và khoảng trắng."""
    return normalize_text(value).casefold()


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file đầu vào: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    required = {"id", "text", "label"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"Thiếu cột bắt buộc: {', '.join(sorted(missing_columns))}")

    if df["label"].isna().any():
        raise ValueError("Cột label có giá trị thiếu; cần rà soát trước khi chia dữ liệu.")
    labels = pd.to_numeric(df["label"], errors="coerce")
    if labels.isna().any() or not labels.isin(LABEL_NAMES).all():
        found = sorted(df.loc[~labels.isin(LABEL_NAMES), "label"].astype(str).unique())
        raise ValueError(f"Nhãn phải là 0 (legitimate) hoặc 1 (scam); giá trị lạ: {found}")
    df["label"] = labels.astype("int64")

    # Không âm thầm xóa dòng thiếu text; báo lỗi để người dùng có thể rà soát.
    df["text"] = df["text"].map(normalize_text)
    empty_text = df["text"].eq("")
    if empty_text.any():
        raise ValueError(f"Có {int(empty_text.sum())} dòng text rỗng sau chuẩn hóa.")

    df["_dedup_key"] = df["text"].map(duplicate_key)
    conflicting = df.groupby("_dedup_key")["label"].nunique()
    conflict_keys = conflicting[conflicting > 1].index
    if len(conflict_keys):
        examples = df.loc[df["_dedup_key"].isin(conflict_keys), ["id", "label", "text"]]
        examples = examples.head(5).to_dict(orient="records")
        raise ValueError(
            f"Có {len(conflict_keys)} nhóm nội dung trùng nhưng khác nhãn. "
            f"Rà soát thủ công trước khi tiếp tục. Ví dụ: {examples}"
        )

    before = len(df)
    df = df.drop_duplicates(subset="_dedup_key", keep="first").copy()
    print(f"Đã loại {before - len(df):,} dòng trùng nội dung.")
    return df.drop(columns="_dedup_key").reset_index(drop=True)


def split_dataset(df: pd.DataFrame, test_size: float, val_size: float, seed: int):
    if test_size <= 0 or val_size <= 0 or test_size + val_size >= 1:
        raise ValueError("test_size và val_size phải > 0, tổng nhỏ hơn 1.")

    train, remainder = train_test_split(
        df,
        test_size=test_size + val_size,
        random_state=seed,
        stratify=df["label"],
    )
    relative_test_size = test_size / (test_size + val_size)
    validation, test = train_test_split(
        remainder,
        test_size=relative_test_size,
        random_state=seed,
        stratify=remainder["label"],
    )
    train = train.copy()
    validation = validation.copy()
    test = test.copy()
    train["split"] = "train"
    validation["split"] = "validation"
    test["split"] = "test"
    return train, validation, test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="CSV đầu vào")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_dataset(args.input)
    train, validation, test = split_dataset(df, args.test_size, args.val_size, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat([train, validation, test], ignore_index=True)
    combined.to_csv(args.output_dir / "dataset_preprocessed.csv", index=False, encoding="utf-8-sig")
    train.to_csv(args.output_dir / "train.csv", index=False, encoding="utf-8-sig")
    validation.to_csv(args.output_dir / "validation.csv", index=False, encoding="utf-8-sig")
    test.to_csv(args.output_dir / "test.csv", index=False, encoding="utf-8-sig")

    print(f"Tổng sau khử trùng lặp: {len(combined):,} dòng")
    print(f"Đã lưu kết quả tại: {args.output_dir}")
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        print(f"\n{name}: {len(part):,} dòng ({len(part) / len(combined):.1%})")
        print(part["label"].map(LABEL_NAMES).value_counts().to_string())


if __name__ == "__main__":
    main()
