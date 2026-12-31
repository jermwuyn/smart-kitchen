"""T32, bước 1: chọn ảnh nguyên liệu từ LVIS và gắn mã nguyên liệu.

LVIS là bộ nhãn làm trên ảnh chụp thật của COCO, một ảnh thường có nhiều món.
Script chỉ đọc file nhãn, chưa tải ảnh nào. Bước 2 mới tải và nhìn ảnh để lọc tiếp.

Chạy ở thư mục gốc của repo:  python data/training/select_lvis_photos.py
Kết quả: data/training/output/lvis_candidates.csv
         data/training/output/lvis_candidate_counts.csv
"""
import csv
import json
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
THU_MUC = Path(__file__).resolve().parent
RAW = THU_MUC / "images" / "raw"
OUTPUT = THU_MUC / "output"
FILE_MA = THU_MUC.parent / "ingredients" / "ingredient_ids.json"
NGUON = [
    "https://dl.fbaipublicfiles.com/LVIS/",  # trang chính thức
    "https://huggingface.co/datasets/ShantyCam/lvis-annotations/resolve/main/",  # bản sao
]
FILE_NHAN = ["lvis_v1_train.json.zip", "lvis_v1_val.json.zip"]

# Nhãn của LVIS -> mã nguyên liệu. Nhãn không có ở đây thì không dùng.
GHEP_NHAN = {
    # rau củ
    "carrot": "ing_ca_rot", "potato": "ing_khoai_tay", "sweet_potato": "ing_khoai_lang",
    "tomato": "ing_ca_chua", "cucumber": "ing_dua_leo", "zucchini": "ing_bi_ngoi",
    "pumpkin": "ing_bi_do", "eggplant": "ing_ca_tim", "bell_pepper": "ing_ot_chuong",
    "chili_(vegetable)": "ing_ot", "edible_corn": "ing_bap", "green_bean": "ing_dau_que",
    "pea_(food)": "ing_dau_ha_lan", "broccoli": "ing_bong_cai_xanh",
    "cauliflower": "ing_bong_cai_trang", "lettuce": "ing_xa_lach", "celery": "ing_can_tay",
    "asparagus": "ing_mang_tay", "onion": "ing_hanh_tay", "green_onion": "ing_hanh_la",
    "garlic": "ing_toi", "ginger": "ing_gung", "mushroom": "ing_nam_mo",
    # trái cây
    "banana": "ing_chuoi", "apple": "ing_tao", "orange_(fruit)": "ing_cam",
    "lemon": "ing_chanh", "lime": "ing_chanh", "strawberry": "ing_dau_tay",
    "grape": "ing_nho", "pineapple": "ing_thom", "watermelon": "ing_dua_hau",
    "avocado": "ing_trai_bo", "kiwi_fruit": "ing_kiwi", "papaya": "ing_du_du",
    "coconut": "ing_dua_tuoi",
    # thịt, trứng, sữa, hải sản, đồ khô
    "beef_(food)": "ing_thit_bo", "steak_(food)": "ing_thit_bo", "ham": "ing_thit_nguoi",
    "sausage": "ing_xuc_xich", "egg": "ing_trung_ga", "boiled_egg": "ing_trung_ga",
    "prawn": "ing_tom", "salmon_(food)": "ing_ca_hoi", "bean_curd": "ing_dau_hu",
    "milk": "ing_sua_tuoi", "yogurt": "ing_sua_chua", "butter": "ing_bo_lat",
    "bread": "ing_banh_mi", "baguet": "ing_banh_mi", "cookie": "ing_banh_quy",
    "peanut_butter": "ing_bo_dau_phong", "honey": "ing_mat_ong",
    "olive_oil": "ing_dau_olive", "almond": "ing_hanh_nhan",
}

# Ảnh có các món này thường là món đã nấu xong, không phải nguyên liệu.
MON_DA_NAU = {
    "pizza", "sandwich", "hamburger", "salad", "soup", "stew", "cake", "birthday_cake",
    "chocolate_cake", "wedding_cake", "cupcake", "pastry", "pie", "burrito", "taco",
    "quesadilla", "lasagna", "omelet", "casserole", "sushi", "egg_roll", "pancake",
    "waffle", "French_toast", "coleslaw", "mashed_potato", "quiche", "toast_(food)",
    "bun", "doughnut", "patty_(food)", "meatball",
}

DIEN_TICH_NHO_NHAT = 0.01  # món phải chiếm ít nhất 1% diện tích ảnh
TOI_DA_MOI_MA = 400        # đủ dư để bước 2 lọc tiếp bằng cách nhìn ảnh


def tai_file_nhan():
    """Tải file nhãn (khoảng 414 MB) nếu máy chưa có."""
    RAW.mkdir(parents=True, exist_ok=True)
    for ten in FILE_NHAN:
        dich = RAW / ten
        if dich.exists():
            continue
        print("Đang tải", ten, "...")
        tam = dich.with_suffix(".part")
        for nguon in NGUON:
            try:
                urllib.request.urlretrieve(nguon + ten, tam)
                tam.replace(dich)
                break
            except OSError as loi:
                print("Không tải được từ", nguon, "-", loi)
        else:
            sys.exit("Không nguồn nào tải được, kiểm tra lại mạng rồi chạy lại.")


def bo_duong_vien(o):
    """Bỏ đường viền từng món ngay khi đọc, vì phần này nặng nhất và không dùng đến."""
    o.pop("segmentation", None)
    return o


def doc_nhan(duong_dan):
    with zipfile.ZipFile(duong_dan) as z:
        ten = next(n for n in z.namelist() if n.endswith(".json") and "MACOSX" not in n)
        with z.open(ten) as f:
            return json.load(f, object_hook=bo_duong_vien)


def doc_ung_vien(data, dem):
    """Trả về các ảnh có nguyên liệu, sau khi bỏ món đã nấu và món quá nhỏ."""
    ten_nhan = {c["id"]: c["name"] for c in data["categories"]}
    giay_phep = {g["id"]: g["name"] for g in data.get("licenses", [])}
    nhan_cua_anh = {}
    for a in data["annotations"]:
        ten = ten_nhan[a["category_id"]]
        d = nhan_cua_anh.setdefault(a["image_id"], {})
        d[ten] = max(d.get(ten, 0), a["bbox"][2] * a["bbox"][3])

    ung_vien = []
    for anh in data["images"]:
        nhan = nhan_cua_anh.get(anh["id"], {})
        co_ma = [t for t in nhan if t in GHEP_NHAN]
        if not co_ma:
            continue
        dem["có nguyên liệu"] += 1
        if MON_DA_NAU & nhan.keys() and "refrigerator" not in nhan:
            dem["bỏ: món đã nấu"] += 1
            continue
        nho_nhat = DIEN_TICH_NHO_NHAT * anh["width"] * anh["height"]
        ma = sorted({GHEP_NHAN[t] for t in co_ma if nhan[t] >= nho_nhat})
        if not ma:
            dem["bỏ: món quá nhỏ"] += 1
            continue
        ung_vien.append({
            "image_id": anh["id"], "ingredient_ids": ma,
            "has_fridge": "refrigerator" in nhan,
            "license": giay_phep.get(anh["license"], str(anh["license"])),
            "url": anh["coco_url"],
        })
    return ung_vien


def chon_anh(ung_vien):
    """Ưu tiên ảnh tủ lạnh và ảnh nhiều món; mã hiếm được chọn trước mã phổ biến."""
    tong = Counter(m for u in ung_vien for m in u["ingredient_ids"])
    thu_tu = sorted(ung_vien, key=lambda u: (
        not u["has_fridge"], -len(u["ingredient_ids"]), u["image_id"]))
    da_chon, dem = {}, Counter()
    for ma in sorted(tong, key=lambda m: (tong[m], m)):
        for u in thu_tu:
            if dem[ma] >= TOI_DA_MOI_MA:
                break
            if ma in u["ingredient_ids"] and u["image_id"] not in da_chon:
                da_chon[u["image_id"]] = u
                dem.update(u["ingredient_ids"])
    return sorted(da_chon.values(), key=lambda u: u["image_id"]), tong, dem


def main():
    with open(FILE_MA, encoding="utf-8") as f:
        ten_viet = {m["canonicalKey"]: m["nameVi"] for m in json.load(f)}
    sai = set(GHEP_NHAN.values()) - ten_viet.keys()
    assert not sai, f"Mã không có trong ingredient_ids.json: {sai}"

    tai_file_nhan()
    dem, ung_vien = Counter(), []
    for ten in FILE_NHAN:
        print("Đang đọc", ten, "...")
        ung_vien += doc_ung_vien(doc_nhan(RAW / ten), dem)
    chon, tong, so_anh = chon_anh(ung_vien)

    OUTPUT.mkdir(exist_ok=True)
    with open(OUTPUT / "lvis_candidates.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, ["image_id", "ingredient_ids", "has_fridge", "license", "url"])
        w.writeheader()
        for u in chon:
            w.writerow({**u, "ingredient_ids": " ".join(u["ingredient_ids"])})
    with open(OUTPUT / "lvis_candidate_counts.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ingredient_id", "name_vi", "available_photos", "selected_photos"])
        for ma, n in tong.most_common():
            w.writerow([ma, ten_viet[ma], n, so_anh[ma]])

    for k, v in dem.items():
        print(f"{k}: {v}")
    print("còn lại:", len(ung_vien))
    print("ĐÃ CHỌN:", len(chon), "ảnh,", len(so_anh), "mã")
    print("ảnh có từ 2 món trở lên:", sum(len(u["ingredient_ids"]) > 1 for u in chon))
    print("ảnh có tủ lạnh:", sum(u["has_fridge"] for u in chon))
    print("mã dưới 50 ảnh:", ", ".join(ten_viet[m] for m, n in so_anh.items() if n < 50))


if __name__ == "__main__":
    main()
