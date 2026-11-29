import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import config as C

# Đường dẫn đến hai file nguồn
file1 = C.RAW_DATA_DIR / "scam_sms_dataset.csv"
file2 = C.RAW_DATA_DIR / "scam_sms_dataset(1).csv"

# Đọc hai file nguồn
df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)

# Chỉ lấy cột text và label
df1 = df1[["text", "label"]]
df2 = df2[["text", "label"]]

# Gộp hai dataset
df = pd.concat([df1, df2], ignore_index=True)

# Chuẩn hóa label
df["label"] = df["label"].astype(str).str.strip().str.lower()

# Chỉ giữ hai label legitimate và scam
df = df[df["label"].isin(["legitimate", "scam"])].copy()

# Chuyển label thành số
# legitimate = 0
# scam = 1
df["label"] = df["label"].map({
    "legitimate": 0,
    "scam": 1
})

# Đánh lại ID từ 1
df.insert(0, "id", range(1, len(df) + 1))

# Lưu file kết quả
df.to_csv(
    C.PROCESSED_DATA_DIR / "dataset.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Đã gộp thành công!")
print("Tổng số dữ liệu:", len(df))
print("\nPhân bố label:")
print(df["label"].value_counts().sort_index())

print("\nCác cột:")
print(df.columns.tolist())
