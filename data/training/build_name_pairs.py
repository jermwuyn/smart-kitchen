"""T31 - Bước 3: gộp mọi cách gọi tên thành một bộ data để train T16.

Chạy SAU clean_recipes.py và label_products.py, từ thư mục smart-kitchen:
  python data/training/build_name_pairs.py
Kết quả: data/training/output/ingredient_name_pairs.csv, gồm các cột
  raw_name        tên thô, như người dùng gõ hoặc như trên hoá đơn
  ingredient_id   mã đúng; để trống nghĩa là "không thuộc mã nào"
  standard_name   tên chuẩn của mã
  source          recipe (DS300), product (siêu thị), standard (chính tên chuẩn)
"""
import sys

import pandas as pd

from clean_recipes import BO_QUA, QUA_CHUNG, TACH_DOI, THU_MUC, doc_cong_thuc, doc_ma, noi_ma, tach_ten_mon

sys.stdout.reconfigure(encoding="utf-8")
RA = THU_MUC / "output"
TOI_DA = 40  # mỗi mã lấy tối đa 40 tên sản phẩm, để mì gói không lấn át mã khác
TOI_DA_KHONG_MA = 300  # mỗi loại "không có mã" lấy tối đa 300 tên
HAT_GIONG = 42  # để ai chạy lại cũng ra đúng kết quả này


def lay_ten_cong_thuc(bang_ma):
    ten_ma = {}
    for o in doc_cong_thuc()["Nguyên liệu"]:
        for ten in tach_ten_mon(o, bang_ma):
            if ten in BO_QUA or ten in QUA_CHUNG or ten in TACH_DOI:
                continue
            ma = noi_ma(ten, bang_ma)
            if len(ma) == 1:
                ten_ma[ten] = ma[0]
    return sorted(ten_ma.items())


def lay_toi_da(bang, cot, so):
    """Trộn ngẫu nhiên rồi lấy tối đa `so` dòng cho mỗi giá trị của cột `cot`."""
    return bang.sample(frac=1, random_state=HAT_GIONG).groupby(cot).head(so).sort_index()


if __name__ == "__main__":
    bang_ma = doc_ma()
    ten_chuan = {ma: ten for ten, ma in bang_ma.items()}

    chuan = pd.DataFrame(bang_ma.items(), columns=["raw_name", "ingredient_id"]).assign(source="standard")
    mon = pd.DataFrame(lay_ten_cong_thuc(bang_ma), columns=["raw_name", "ingredient_id"]).assign(source="recipe")
    hang = pd.read_csv(RA / "product_names.csv").assign(source="product")
    khong = pd.read_csv(RA / "products_without_id.csv").assign(source="product")
    hang = lay_toi_da(hang, "ingredient_id", TOI_DA)
    khong = lay_toi_da(khong, "reason", TOI_DA_KHONG_MA)

    bang = pd.concat([chuan, mon, hang, khong[["raw_name", "source"]]], ignore_index=True)
    khoa = bang.raw_name.str.lower()
    mau_thuan = bang.assign(khoa=khoa).groupby("khoa").ingredient_id.nunique()
    if (mau_thuan > 1).any():
        raise SystemExit(f"Một tên có hai mã: {mau_thuan[mau_thuan > 1].index.tolist()}")
    bang = bang[~khoa.duplicated()]
    bang["standard_name"] = bang.ingredient_id.map(ten_chuan)
    bang = bang[["raw_name", "ingredient_id", "standard_name", "source"]]
    bang = bang.sort_values(["ingredient_id", "source", "raw_name"], na_position="last")
    bang.to_csv(RA / "ingredient_name_pairs.csv", index=False, encoding="utf-8-sig")

    co_ma = bang.dropna(subset=["ingredient_id"])
    so_ten = co_ma.ingredient_id.value_counts()
    print(len(bang), "tên, không trùng")
    print(len(co_ma), "tên có mã,", len(bang) - len(co_ma), "tên không thuộc mã nào")
    print(so_ten.size, "trên", len(bang_ma), "mã có mặt")
    print((so_ten >= 3).sum(), "mã có từ 3 tên trở lên,", (so_ten == 1).sum(), "mã chỉ có đúng tên chuẩn")
    print("Các mã chỉ có tên chuẩn:", ", ".join(sorted(ten_chuan[m] for m in so_ten[so_ten == 1].index)))
