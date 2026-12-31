"""T04a - Bước 1: đếm tên nguyên liệu hay gặp trong data DS300.

Chạy từ thư mục smart-kitchen:  python data/ingredients/count_ingredient_names.py
Kết quả: data/ingredients/ingredient_name_counts.csv
"""
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")  # để terminal Windows in được tiếng Việt
THU_MUC = Path(__file__).parent
GOC = "https://raw.githubusercontent.com/QuocAn55/DS300/main/Data/Raw%20Dataset/"


def tach_ten(o):
    o = unicodedata.normalize("NFC", str(o)).lower()  # 1. cùng một kiểu mã hoá
    o = re.sub(r"(gia vị|ăn kèm|trang trí)\s*:", ",", o)  # 2. bỏ nhãn, giữ tên phía sau
    o = re.sub(r"\(.*?\)", " ", o)  # 3. bỏ ghi chú trong ngoặc
    ten = set()
    for manh in re.split(r"[,;\n]", o):  # 4. cắt thành từng nguyên liệu
        manh = re.split(r"[:\d½¼¾]", manh)[0]  # 5. bỏ số lượng
        manh = " ".join(manh.split()).strip(' .-*"')
        if 1 < len(manh) <= 30:
            ten.add(manh)
    return ten


def doc_cac_mon():
    """Trả về danh sách, mỗi phần tử là tập tên nguyên liệu của một món."""
    bang = pd.concat([pd.read_csv(GOC + "food_dataset_cookyweb.csv"),
                      pd.read_csv(GOC + "food_dataset_mnmnweb.csv")])
    return [tach_ten(o) for o in bang["Nguyên liệu"].fillna("")]


def dem_ten(cac_mon):
    dem = Counter()
    for ten in cac_mon:
        dem.update(ten)  # 6. mỗi món tính một lần
    return pd.DataFrame(dem.most_common(), columns=["ten", "so_mon"])


if __name__ == "__main__":
    cac_mon = doc_cac_mon()
    ket_qua = dem_ten(cac_mon)
    ket_qua.head(500).to_csv(THU_MUC / "ingredient_name_counts.csv", index=False, encoding="utf-8-sig")
    print(len(cac_mon), "món,", len(ket_qua), "tên khác nhau")
    print(ket_qua.head(40).to_string())
