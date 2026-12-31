"""T31 - Bước 2: gắn mã nguyên liệu cho tên sản phẩm siêu thị (dùng cho T16).

Chạy từ thư mục smart-kitchen:  python data/training/label_products.py
Kết quả (nằm trong data/training/output):
  product_names.csv      tên sản phẩm có mã, ví dụ "Hạt nêm Knorr 400g" -> ing_hat_nem
  products_without_id.csv  sản phẩm không có mã, kèm lý do

Muốn sửa cách gắn mã thì sửa bảng QUY_TAC rồi chạy lại.
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
THU_MUC = Path(__file__).parent
MA_JSON = THU_MUC.parent / "ingredients" / "ingredient_ids.json"
GOC = ("https://raw.githubusercontent.com/levanminh20082006-commits/"
       "ADY201m-so-sanh-gia-BHX-WinMart/main/data/processed_py/clean_observations.csv")

NHOM_BO = {"household_cleaning", "personal_care"}  # bột giặt, dầu gội...: không ăn được

# Phần đầu chỉ cách đóng gói: "Thùng 30 gói", "Lốc 4 hộp", "[Có thịt thật]"
DONG_GOI = re.compile(
    r"^(\[.*?\]\s*)?((thùng|lốc|bộ|combo|hộp|gói|túi|vỉ)\s+)?"
    r"(\d+\s+(gói|hộp|chai|can|lon|ly|bịch|túi|tuýp|hũ|lọ|cái|khay|tô)\s+)?")

# Mỗi dòng: (mẫu ở ĐẦU tên, mẫu thấy thì KHÔNG nhận, tên chuẩn). Xét từ trên xuống,
# lấy dòng đầu tiên khớp, nên trường hợp riêng phải đứng trước trường hợp chung.
QUY_TAC = [
    # dầu, giấm
    (r"dầu (hào)", None, "dầu hào"),
    (r"dầu mè", None, "dầu mè"),
    (r"dầu (ăn |rán )?(ô ?liu|ôliu|o liu|olive)", None, "dầu olive"),
    (r"(dầu (ăn|thực vật|đậu nành|nành|hướng dương|gạo|hạt cải)|hướng dương simply|orchid dầu)", None, "dầu ăn"),
    (r"(giấm|dấm) (gạo|táo|ăn|nuôi)", None, "giấm"),
    # nước chấm
    (r"nước mắm chay|mắm chay", None, "nước mắm chay"),
    (r"nước mắm", r"pha tỏi ớt", "nước mắm"),
    (r"nước chấm (nam ngư|đầu bếp tôm)", r"tỏi", "nước mắm"),
    (r"nước tương", r"tỏi ớt", "nước tương"),
    (r"tương ớt", None, "tương ớt"),
    (r"(tương cà|nam dương tương cà)", None, "tương cà"),
    (r"(kewpie )?(sốt|xốt) (aij - mayo|mayonn?aise)", None, "sốt mayonnaise"),
    (r"sa tế", None, "sa tế"),
    # gia vị khô
    (r"(neptune )?hạt (nêm|hêm).*chay", None, "hạt nêm chay"),
    (r"(neptune )?hạt (nêm|hêm)", None, "hạt nêm"),
    (r"(bột ngọt|mì chính)", None, "bột ngọt"),
    (r"bột canh", None, "bột canh"),
    (r"muối (biển|sấy|hạt|hồng|i-?ốt|tinh)", None, "muối"),
    (r"tiêu (đen|sọ|trắng|xay)", None, "tiêu"),
    (r"nghệ bột|bột nghệ", None, "bột nghệ"),
    (r"bột (vianco )?(cà ri|cary)", None, "bột cà ri"),
    (r"ngũ vị hương", None, "ngũ vị hương"),
    (r"hoa hồi", None, "hoa hồi"),
    (r"quế", None, "quế"),
    (r"nước màu", None, "nước màu"),
    (r"nước cốt dừa", None, "nước cốt dừa"),
    (r"mật [oô]ng", None, "mật ong"),
    # đường
    (r"đường thốt nốt", None, "đường thốt nốt"),
    (r"đường phèn", None, "đường phèn"),
    (r"đường (đen|nâu)", None, "đường nâu"),
    (r"đường lỏng", None, "nước đường"),
    (r"đường", r"ăn kiêng", "đường"),
    # sữa
    (r"(sữa|kem) đặc|creamer đặc", None, "sữa đặc"),
    (r"sữa chua", r"uống|lên men|men sống|yomost|fristi|top ?kid|susu", "sữa chua"),  # bỏ loại để uống
    (r"(meadow fresh )?sữa (tươi|tiệt trùng|thanh trùng)|sữa dinh dưỡng (dutch lady|vinamilk|nutimilk|có đường)",
     r"dâu|socola|sô cô la|chuối|dưa lưới|hương|vị (?!tự nhiên)", "sữa tươi"),
    (r"phô mai (kem|tươi kem)|cream cheese", None, "kem phô mai"),
    (r"phô mai", r"dâu|vani|socola|hoa quả|ăn vị|sữa chua", "phô mai"),
    (r"bơ (lạt|nhạt)", None, "bơ lạt"),
    (r"kem sữa.*whipp", None, "kem whipping"),
    # mì, bún, bánh khô
    (r"nui ", None, "nui"),
    (r"(mì|mỳ) (ý|spaghett)", r"sốt|xốt", "mì ý"),
    (r"bánh tráng|bánh đa nem", None, "bánh tráng"),
    (r"bún (khô|tươi)", None, "bún"),
    (r"bánh phở|phở (khô|tươi)", r"thịt|bò|gà", "bánh phở"),
    (r"miến (dong|khô|mộc|đậu xanh)|ottogi miến", None, "miến"),
    (r"(hảo hảo )?(mì|mỳ)", None, "mì gói"),
    # bánh, hạt, nước dừa
    (r"bánh quy", None, "bánh quy"),
    (r"hạt điều", None, "hạt điều"),
    (r"(hạt )?hạnh nhân", None, "hạnh nhân"),
    (r"socola đen", r"hạt|hạnh nhân", "chocolate đen"),
    (r"nước dừa", None, "nước dừa tươi"),
]


def lam_gon(ten):
    """Chữ thường, cùng kiểu mã hoá, bỏ ký tự ẩn và khoảng trắng thừa."""
    ten = unicodedata.normalize("NFC", str(ten)).replace("\u200b", "").lower()
    return " ".join(ten.split())


def bo_dong_goi(ten):
    """"thùng 30 gói mì hảo hảo 75g" -> "mì hảo hảo 75g" """
    return DONG_GOI.sub("", ten)


def khoa_trung(ten):
    """Bỏ thêm khối lượng và từ chỉ bao bì. Hai tên cùng khoá là một sản phẩm khác cỡ."""
    ten = re.sub(r"\d+([.,]\d+)?\s*(kg|gr|g|ml|lít|lit|l)\b", " ", bo_dong_goi(ten))
    ten = re.sub(r"\b(thùng|lốc|gói|hộp|chai|can|lon|lọ|hũ|túi|bịch|tuýp|x|\d+)\b", " ", ten)
    return " ".join(re.sub(r"[^\w\s]", " ", ten).split())


def gan_ten_chuan(ten):
    """Trả về tên chuẩn, hoặc None nếu không nên có mã."""
    ten = bo_dong_goi(ten)
    for mau, tru, chuan in QUY_TAC:
        if re.match(mau, ten):
            return None if tru and re.search(tru, ten) else chuan
    return None


if __name__ == "__main__":
    bang_ma = {d["nameVi"].lower(): d["canonicalKey"]
               for d in json.loads(MA_JSON.read_text(encoding="utf-8"))}
    thieu = {c for *_, c in QUY_TAC} - set(bang_ma)
    if thieu:
        raise SystemExit(f"Tên chuẩn chưa có trong ingredient_ids.json: {thieu}")

    bang = pd.read_csv(GOC)
    co_ma, khong_ma, da_gap, trung = [], [], set(), 0
    for ten_goc, nhom in zip(bang["name_clean"], bang["group"]):
        ten = lam_gon(ten_goc)
        ten_goc = " ".join(str(ten_goc).replace("\u200b", "").split())
        khoa = khoa_trung(ten)
        if khoa in da_gap:
            trung += 1
            continue
        da_gap.add(khoa)
        chuan = None if nhom in NHOM_BO else gan_ten_chuan(ten)
        if chuan:
            co_ma.append((ten_goc, bang_ma[chuan]))
        else:
            ly_do = "không phải đồ ăn" if nhom in NHOM_BO else "đồ ăn nhưng không có mã phù hợp"
            khong_ma.append((ten_goc, nhom, ly_do))

    ra = THU_MUC / "output"
    ra.mkdir(exist_ok=True)
    bang_co = pd.DataFrame(co_ma, columns=["raw_name", "ingredient_id"])
    bang_khong = pd.DataFrame(khong_ma, columns=["raw_name", "group", "reason"])
    bang_co.to_csv(ra / "product_names.csv", index=False, encoding="utf-8-sig")
    bang_khong.to_csv(ra / "products_without_id.csv", index=False, encoding="utf-8-sig")

    print(len(bang), "dòng đọc vào")
    print(trung, "dòng trùng, chỉ khác khối lượng hoặc cách đóng gói")
    print((bang_khong.reason == "không phải đồ ăn").sum(), "tên không phải đồ ăn")
    print((bang_khong.reason != "không phải đồ ăn").sum(), "tên đồ ăn nhưng không có mã phù hợp")
    print(len(bang_co), "tên có mã, thuộc", bang_co.ingredient_id.nunique(), "nguyên liệu")
    print("\nSố tên của mỗi mã:")
    print(", ".join(f"{m} ({n})" for m, n in bang_co.ingredient_id.value_counts().items()))
