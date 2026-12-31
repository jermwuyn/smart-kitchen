"""T32, bước 5a: đếm số lượng từng món trong ảnh LVIS (mỗi món được khoanh một khung).

Chạy ở thư mục gốc của repo:  python data/training/count_lvis_items.py
Kết quả: data/training/output/lvis_item_counts.csv (image_id, ingredient_id, count)
"""
import csv
import sys
from collections import Counter
from pathlib import Path

from select_lvis_photos import FILE_NHAN, GHEP_NHAN, RAW, doc_nhan, tai_file_nhan

sys.stdout.reconfigure(encoding="utf-8")
OUTPUT = Path(__file__).resolve().parent / "output"

if __name__ == "__main__":
    tai_file_nhan()
    with open(OUTPUT / "lvis_photos.csv", encoding="utf-8-sig", newline="") as f:
        giu = {(int(r["image_id"]), m) for r in csv.DictReader(f) for m in r["ingredient_ids"].split()}
    dem = Counter()
    for ten in FILE_NHAN:
        d = doc_nhan(RAW / ten)
        nhan = {c["id"]: GHEP_NHAN.get(c["name"]) for c in d["categories"]}
        dem.update((a["image_id"], nhan[a["category_id"]]) for a in d["annotations"]
                   if (a["image_id"], nhan[a["category_id"]]) in giu)
        del d
    with open(OUTPUT / "lvis_item_counts.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "ingredient_id", "count"])
        w.writerows([a, m, n] for (a, m), n in sorted(dem.items()))
    print(len(dem), "cặp ảnh và nguyên liệu,", sum(dem.values()), "món")
