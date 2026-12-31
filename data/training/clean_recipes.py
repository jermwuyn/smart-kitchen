"""T31 - Bước 1: làm sạch công thức DS300 để train model gợi ý thay thế (T17).

Chạy từ thư mục smart-kitchen:  python data/training/clean_recipes.py
Kết quả (nằm trong data/training/output):
  recipe_ingredients.csv  mỗi dòng là một món và các mã nguyên liệu của món đó
  removed_recipes.csv     các món bị loại, kèm lý do
  unlinked_names.csv      các tên chưa nối được với mã nào
"""
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

THU_MUC = Path(__file__).parent
NGUYEN_LIEU = THU_MUC.parent / "ingredients"
sys.path.insert(0, str(NGUYEN_LIEU))  # để dùng lại code của T04a

from count_ingredient_names import GOC, tach_ten
from merge_ingredient_names import BO_QUA, ten_chuan

IT_NHAT = 3  # món còn ít hơn 3 mã thì loại

# Một tên trong công thức nhưng thật ra là hai nguyên liệu.
TACH_DOI = {
    "hành tỏi băm": ["hành tím", "tỏi"],
    "tỏi ớt băm": ["tỏi", "ớt"],
    "hành ngò": ["hành lá", "ngò rí"],
    "muối tiêu": ["muối", "tiêu"],
}

# Cách gọi khác, bổ sung cho bảng GOP của T04a. Bên trái đổi thành bên phải.
GOP_THEM = {
    "bột nêm": "hạt nêm",
    "kim chi cải thảo": "kim chi",
    "thịt thăn heo": "thịt heo",
    "thịt nạc vai": "thịt heo",
    "nước chanh": "nước cốt chanh",
    "chả cá thác lác": "chả cá",
    "quả bơ": "trái bơ",
    "bơ trái": "trái bơ",
    "bơ chín": "trái bơ",
    "bơ tươi": "trái bơ",
    "tỏi phi": "tỏi",
    "ớt khô": "ớt",
    "sốt cà chua": "tương cà",
}

# Tên quá chung, không rõ là loại nào. Đoán bừa thì model học sai, nên bỏ hẳn.
QUA_CHUNG = {"rau nêm", "rau thơm", "rau sống", "rau", "hành"}

# Nhiều món ghi số lượng ở ĐẦU: "400 gr thăn bò", "1 quả cà chua". Code đếm tên của T04a cắt
# từ con số trở đi nên các dòng này bị mất sạch. Ở đây bỏ số ở đầu trước, rồi mới tách tên.
SO_O_DAU = re.compile(r"(^|[,;\n])\s*(?:khoảng\s+)?[\d½¼¾][\d½¼¾/.\-– ]*")
DON_VI = re.compile(
    r"^(kg|gram|gr|g|ml|lít|lit|l|mcf|mc|tsp|tbsp|cup|(?:muỗng|thìa)(?: cà phê| canh| cafe| nhỏ| lớn)?"
    r"|chén|bát|ly|cốc|gói|hộp|lon|chai|hũ|bịch|quả|trái|củ|cây|con|miếng|tép|nhánh|bó|cái|ít)\s+")


# Các chữ chỉ cách cắt, sơ chế, kích cỡ. Nếu phần đuôi của một tên chỉ gồm các chữ này
# thì vẫn là nguyên liệu đó: "cà rốt cắt hạt lựu" -> "cà rốt". Không có "khô", "xanh",
# "muối", "chiên" vì đổi hẳn món: mực khô khác mực, đu đủ xanh khác đu đủ chín.
CHU_MO_TA = set("""cắt thái xắt chặt chẻ bào băm bằm bắm xay giã đập dập giập bể nhuyễn nhỏ lớn to
    vừa mỏng dày sợi lát khoanh khúc miếng khối vuông que thanh múi cau rối chỉ hạt lựu răng cưa
    lột bóc gọt cạo bỏ tách vỏ đuôi đầu ruột lưng rút lọc xương không da phi lê philê phi-lê phile file fillet
    filet làm rửa sạch nguyên con củ trái cây cọng tép tươi sống luộc chín già non ngâm nở mềm để ráo
    loại size đã sẵn""".split())
KHONG_BO = {  # nhìn giống chữ mô tả nhưng là món khác
    "bắp trái non", "sườn heo non", "trứng non", "trứng gà non", "cá rô phi",
    "đu đủ bào", "đu đủ sợi", "chuối bào", "bơ nhỏ",
}


def doc_ma():
    """Trả về bảng tra: tên chuẩn viết thường -> mã, ví dụ "thịt heo" -> ing_thit_heo."""
    ds = json.loads((NGUYEN_LIEU / "ingredient_ids.json").read_text(encoding="utf-8"))
    return {d["nameVi"].lower(): d["canonicalKey"] for d in ds}


def noi_ma(ten, bang_ma):
    """Đổi một tên thô thành danh sách mã. Không nối được thì trả về danh sách rỗng."""
    cac_ten = TACH_DOI.get(ten) or [GOP_THEM.get(ten) or ten_chuan(ten)]
    cac_ma = [bang_ma[t] for t in cac_ten if t in bang_ma]
    return cac_ma or bo_duoi(ten, bang_ma)


def bo_duoi(ten, bang_ma):
    """Bỏ dần các chữ mô tả ở cuối tên cho đến khi gặp một tên đã có mã."""
    chu = ten.split()
    while len(chu) > 1 and chu[-1] in CHU_MO_TA and " ".join(chu) not in KHONG_BO:
        if chu[0] == "thịt" and chu[-1] in {"xay", "băm", "bằm"}:
            return []  # thịt xay có mã riêng, không đoán là thịt nguyên miếng
        chu.pop()
        ngan = " ".join(chu)
        chuan = GOP_THEM.get(ngan) or ten_chuan(ngan)
        if chuan in bang_ma:
            return [bang_ma[chuan]]
    return []


def tach_ten_mon(o, bang_ma):
    """Giống tach_ten của T04a, nhưng đọc được cả số lượng ghi ở đầu."""
    o = unicodedata.normalize("NFC", str(o)).lower()
    cac_ten = set()
    for ten in tach_ten(SO_O_DAU.sub(r"\1", o)):
        # "củ cải trắng" đã là tên đúng nên giữ nguyên, "củ cà rốt" thì mới bỏ chữ "củ"
        cac_ten.add(ten if noi_ma(ten, bang_ma) else DON_VI.sub("", ten))
    return cac_ten


def doc_cong_thuc():
    cac_bang = []
    for nguon in ["cookyweb", "mnmnweb"]:
        bang = pd.read_csv(GOC + f"food_dataset_{nguon}.csv")
        bang["ma_mon"] = [f"{nguon}_{i}" for i in range(len(bang))]
        cac_bang.append(bang)
    return pd.concat(cac_bang, ignore_index=True)


if __name__ == "__main__":
    bang_ma = doc_ma()
    giu, loai, chua_noi = [], [], Counter()
    da_gap = {}  # bộ mã -> món đầu tiên có bộ mã đó
    so_ten = so_noi = 0

    for mon in doc_cong_thuc().itertuples():
        ten_mon = " ".join(str(mon[2]).split())
        cac_ma = set()
        for ten in tach_ten_mon(mon[7], bang_ma):
            if ten in BO_QUA or ten in QUA_CHUNG:  # nước, gia vị, rau thơm...: không cụ thể
                continue
            ma = noi_ma(ten, bang_ma)
            cac_ma.update(ma)
            so_ten += 1
            so_noi += bool(ma)
            if not ma:
                chua_noi[ten] += 1

        bo_ma = " ".join(sorted(cac_ma))
        if len(cac_ma) < IT_NHAT:
            loai.append((mon.ma_mon, ten_mon, f"còn dưới {IT_NHAT} nguyên liệu", bo_ma))
        elif bo_ma in da_gap:
            loai.append((mon.ma_mon, ten_mon, f"trùng nguyên liệu với {da_gap[bo_ma]}", bo_ma))
        else:
            da_gap[bo_ma] = mon.ma_mon
            giu.append((mon.ma_mon, ten_mon, len(cac_ma), bo_ma))

    ra = THU_MUC / "output"
    ra.mkdir(exist_ok=True)
    bang_giu = pd.DataFrame(giu, columns=["dish_id", "dish_name", "n_ingredients", "ingredient_ids"])
    bang_loai = pd.DataFrame(loai, columns=["dish_id", "dish_name", "reason", "ingredient_ids"])
    bang_chua = pd.DataFrame(chua_noi.most_common(), columns=["raw_name", "n_dishes"])
    bang_giu.to_csv(ra / "recipe_ingredients.csv", index=False, encoding="utf-8-sig")
    bang_loai.to_csv(ra / "removed_recipes.csv", index=False, encoding="utf-8-sig")
    bang_chua.to_csv(ra / "unlinked_names.csv", index=False, encoding="utf-8-sig")

    trung = bang_loai.reason.str.startswith("trùng").sum()
    print(len(giu) + len(loai), "món đọc vào")
    print(len(loai) - trung, f"món loại vì còn dưới {IT_NHAT} nguyên liệu")
    print(trung, "món loại vì trùng nguyên liệu với món khác")
    print(len(giu), "món giữ lại")
    print(f"{so_noi / so_ten:.0%} lượt tên nối được với mã,", len(chua_noi), "tên chưa nối được")
    da_dung = {m for g in giu for m in g[3].split()}
    print(len(da_dung), "trên", len(bang_ma), "mã có xuất hiện trong các món giữ lại")
    print("\n30 tên hay gặp nhất CHƯA nối được:")
    print(", ".join(f"{t} ({n})" for t, n in chua_noi.most_common(30)))
