"""T04a - Bước 3: đặt mã cho từng nguyên liệu và xuất file JSON.

Chạy từ thư mục smart-kitchen:  python data/ingredients/build_ingredient_ids.py
Kết quả: data/ingredients/ingredient_ids.json

Mã theo dạng trong SRS: "ing_" + tên không dấu, ví dụ ing_thit_ba_chi.
Sau khi gửi file cho cả nhóm thì chỉ THÊM mã mới, không đổi hoặc xoá mã cũ.
"""
import json
import re
import unicodedata

from count_ingredient_names import THU_MUC
from select_ingredients import NHOM

# Tên bỏ dấu xong mà trùng nhau thì đặt mã riêng ở đây.
# "me" và "mè" đều thành ing_me, nên mỗi tên cần một mã rõ nghĩa hơn.
MA_RIENG = {
    "me": "ing_me_chua",
    "mè": "ing_hat_me",
}


def bo_dau(ten):
    ten = ten.replace("đ", "d")  # chữ đ không tách dấu được như các chữ khác
    tach = unicodedata.normalize("NFD", ten)  # "ế" -> "e" + dấu mũ + dấu sắc
    return "".join(c for c in tach if not unicodedata.combining(c))


def dat_ma(ten):
    return MA_RIENG.get(ten) or "ing_" + bo_dau(ten).replace(" ", "_")


if __name__ == "__main__":
    ket_qua, da_dung = [], {}
    for nhom, ds in NHOM.items():
        for ten in ds.split(","):
            ten = " ".join(ten.split())
            ma = dat_ma(ten)
            if not re.fullmatch(r"ing_[a-z0-9]+(_[a-z0-9]+)*", ma):
                raise SystemExit(f"Mã sai dạng: {ten} -> {ma}")
            if ma in da_dung:
                raise SystemExit(f"Trùng mã {ma}: '{da_dung[ma]}' và '{ten}'. Thêm vào MA_RIENG.")
            da_dung[ma] = ten
            ket_qua.append({"canonicalKey": ma, "nameVi": ten[0].upper() + ten[1:], "category": nhom})

    duong_dan = THU_MUC / "ingredient_ids.json"
    duong_dan.write_text(json.dumps(ket_qua, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(len(ket_qua), "mã, không trùng, đúng dạng")
    for dong in ket_qua[:5]:
        print(dong["canonicalKey"], "-", dong["nameVi"])
