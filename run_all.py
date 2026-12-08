"""Chạy lần lượt quy trình xử lý dữ liệu và huấn luyện mô hình NCKH.

Ví dụ (chạy tại thư mục gốc dự án)::

    python run_all.py
    python run_all.py --only 02,03
    python run_all.py --from 03
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
STEPS = [
    ("01", PROJECT_ROOT / "steps" / "01_merge_file.py"),
    ("02", PROJECT_ROOT / "steps" / "02_eda.py"),
    ("03", PROJECT_ROOT / "steps" / "03_preprocessing.py"),
    ("04", PROJECT_ROOT / "steps" / "04_train_logistic.py"),
    ("05", PROJECT_ROOT / "steps" / "05_train_naive_bayes.py"),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chạy quy trình phát hiện SMS lừa đảo của dự án NCKH.")
    parser.add_argument(
        "--only",
        default="",
        help="Chỉ chạy các bước được chọn, ví dụ: 02,03",
    )
    parser.add_argument(
        "--from",
        dest="start",
        default="",
        help="Chạy từ bước này đến hết, ví dụ: 03",
    )
    args = parser.parse_args(argv)

    step_ids = [step_id for step_id, _ in STEPS]
    if args.only and args.start:
        parser.error("Chỉ dùng một trong hai tùy chọn --only hoặc --from.")
    if args.only:
        selected = [item.strip() for item in args.only.split(",") if item.strip()]
    elif args.start:
        if args.start not in step_ids:
            parser.error(f"Bước không hợp lệ: {args.start}. Các bước hiện có: {step_ids}.")
        selected = step_ids[step_ids.index(args.start):]
    else:
        selected = step_ids

    unknown = sorted(set(selected) - set(step_ids))
    if unknown:
        parser.error(f"Bước không hợp lệ: {unknown}. Các bước hiện có: {step_ids}.")

    timings = []
    overall_start = time.perf_counter()
    for step_id, script_path in STEPS:
        if step_id not in selected:
            continue

        print(f"\n{'=' * 72}\nBắt đầu bước {step_id}: {script_path.name}\n{'=' * 72}", flush=True)
        step_start = time.perf_counter()
        try:
            subprocess.run(
                [sys.executable, str(script_path)],
                cwd=PROJECT_ROOT,
                check=True,
            )
        except subprocess.CalledProcessError as error:
            print(f"Bước {step_id} thất bại, mã lỗi: {error.returncode}.")
            return error.returncode

        elapsed = time.perf_counter() - step_start
        timings.append((step_id, elapsed))
        print(f"\nHoàn tất bước {step_id} trong {elapsed:.1f} giây.", flush=True)

    print("\nThời gian từng bước:")
    for step_id, elapsed in timings:
        print(f"{step_id}: {elapsed:.1f} giây")
    print(f"Tổng thời gian: {time.perf_counter() - overall_start:.1f} giây")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
