"""T13: chia bộ kiểm tra cố định cho cả ba model. Phần "test" không bao giờ được dùng để dạy.

Khoảng 12% để kiểm tra (test), 6% để chọn model trong lúc dạy (val), còn lại để dạy (train).
Những mẫu gần giống nhau luôn nằm cùng một phía, nếu không điểm kiểm tra sẽ cao giả tạo:
  - hóa đơn: cùng một tờ chụp nhiều lần là một nhóm (cột group của label_receipts.py)
  - ảnh nguyên liệu: ảnh gần trùng (so bằng dHash) là một nhóm
  - công thức: các món trùng tên là một nhóm
  - tên nguyên liệu: tên chỉ khác khối lượng, dấu câu là một nhóm; tên có trên hóa đơn test thì thuộc test

Chia bằng cách băm tên nhóm, nên thêm dữ liệu mới không làm xáo trộn mẫu cũ.

Chạy ở thư mục gốc của repo:  python data/training/build_test_split.py
Kết quả: data/evaluation/split_receipts.csv, split_photos.csv, split_recipes.csv, split_names.csv
"""
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")
THU_MUC = Path(__file__).resolve().parent
OUTPUT = THU_MUC / "output"
RA = THU_MUC.parent / "evaluation"
GAN_TRUNG = 10  # hai ảnh cùng mã khác nhau dưới 10/64 điểm thì vào cùng nhóm


def phan(nhom):
    x = int(hashlib.md5(str(nhom).encode()).hexdigest()[:8], 16) % 100
    return "test" if x < 12 else "val" if x < 18 else "train"


def doc(file):
    with open(file, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ghi(ten, cot, dong):
    RA.mkdir(exist_ok=True)
    with open(RA / ten, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cot)
        w.writerows(dong)
    print(f"{ten}: {len(dong)} mẫu,", dict(Counter(d[-1] for d in dong)))


def khoa_ten(t):
    """Bỏ dấu, số, khối lượng, để "Mì Hảo Hảo 75g" và "mi hao hao" thành một."""
    t = unicodedata.normalize("NFD", t.lower()).replace("đ", "d")
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"\d+([.,]\d+)?\s*(kg|gr|g|ml|lit|l)?\b", " ", t)
    return " ".join(sorted(re.findall(r"[a-z]{2,}", t)))


def dhash(p):
    a = list(Image.open(p).convert("L").resize((9, 8)).getdata())
    return sum((a[i * 9 + j] > a[i * 9 + j + 1]) << (i * 8 + j) for i in range(8) for j in range(8))


def main():
    # Hóa đơn. Nhóm = tờ đầu tiên trong các ảnh chụp cùng tờ.
    hd = [json.loads(x) for x in open(OUTPUT / "receipt_labels.jsonl", encoding="utf-8")]
    dau = {}
    for r in hd:
        dau.setdefault(r["group"], r["id"])
    phia_hd = {r["id"]: phan("r" + dau[r["group"]]) for r in hd}
    ghi("split_receipts.csv", ["id", "kind", "split"], [(r["id"], r["kind"], phia_hd[r["id"]]) for r in hd])

    # Ảnh nguyên liệu
    dong = [("lvis/" + r["image_id"], phan("l" + r["image_id"])) for r in doc(OUTPUT / "lvis_photos.csv")]
    theo_ma = defaultdict(list)
    for r in doc(OUTPUT / "kaggle_photos.csv"):
        theo_ma[r["ingredient_ids"]].append(r["image_id"])
    for ma, ds in theo_ma.items():
        nhom = []  # [(dhash, tên ảnh đầu)]
        for ten in ds:
            h = dhash(THU_MUC / "images" / "kaggle" / f"{ten}.jpg")
            dau_nhom = next((t for h2, t in nhom if bin(h ^ h2).count("1") < GAN_TRUNG), ten)
            nhom.append((h, dau_nhom))
            dong.append(("kaggle/" + ten, phan("k" + dau_nhom)))
    ghi("split_photos.csv", ["image", "split"], dong)

    # Công thức
    ghi("split_recipes.csv", ["dish_id", "split"],
        [(r["dish_id"], phan("d" + khoa_ten(r["dish_name"]))) for r in doc(OUTPUT / "recipe_ingredients.csv")])

    # Tên nguyên liệu: cặp tên của T31, tên trên hóa đơn, tên gọi khác trong từ điển
    trong_test = {khoa_ten(x["name"]) for r in hd if phia_hd[r["id"]] == "test" for x in r["items"]}
    tu_dien = json.loads((THU_MUC.parent / "ingredients" / "master_ingredients.json").read_text(encoding="utf-8"))
    mau = {}
    for m in tu_dien:  # từ điển luôn dùng để dạy và để tra, không phải để kiểm tra
        for t in [m["nameVi"], *m["synonyms"]]:
            mau[t.lower()] = (t, m["canonicalKey"], "dictionary", "train")
    for r in doc(OUTPUT / "ingredient_name_pairs.csv"):
        k = khoa_ten(r["raw_name"])
        mau.setdefault(r["raw_name"].lower(), (r["raw_name"], r["ingredient_id"], r["source"],
                       "test" if k in trong_test else phan("n" + k)))
    for r in doc(OUTPUT / "receipt_names.csv"):
        k = khoa_ten(r["raw_name"])
        phia = "test" if k in trong_test else "val" if phan("n" + k) == "val" else "train"
        mau.setdefault(r["raw_name"].lower(), (r["raw_name"], r["ingredient_id"], "receipt", phia))
    # Tên trong bộ gõ tay không được nằm trong phần dạy (trừ từ điển).
    tay = {khoa_ten(r["raw_name"]) for r in doc(RA / "ingredient_names.csv")}
    dong = [m for m in mau.values() if m[2] == "dictionary" or m[3] == "test" or khoa_ten(m[0]) not in tay]
    dong = [(a, b, c, d) for a, b, c, d in dong]
    ghi("split_names.csv", ["raw_name", "ingredient_id", "source", "split"], dong)


if __name__ == "__main__":
    main()
