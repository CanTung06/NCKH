"""Các helper xử lý text dùng chung trong những bước của dự án."""

import re
import unicodedata

import pandas as pd


def normalize_text(value: object, lowercase: bool = False) -> str:
    """Chuẩn hóa Unicode và whitespace, có thể chuyển text thành chữ thường."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFC", str(value))
    if lowercase:
        text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def duplicate_key(value: object) -> str:
    """Tạo duplicate key không phân biệt hoa thường, không sửa text gốc."""
    return normalize_text(value).casefold()
