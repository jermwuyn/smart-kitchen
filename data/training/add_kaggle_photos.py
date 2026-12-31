"""T32, bước 3: bù các nguyên liệu mà LVIS thiếu, lấy từ bảy bộ ảnh trên Kaggle.

Mỗi ảnh ở đây chỉ có một nguyên liệu. Script đọc thẳng file zip qua mạng và chỉ lấy
các ảnh cần dùng, nên không phải tải cả bộ (tổng hơn 5 GB).

Chạy ở thư mục gốc của repo:  python data/training/add_kaggle_photos.py
Nếu đứt mạng thì chạy lại, các nhãn đã lấy xong sẽ được bỏ qua.
Kết quả: data/training/output/kaggle_photos.csv
         data/training/images/review/kaggle_samples.jpg   mỗi hàng là một mã
"""
import csv
import http.client
import io
import json
import random
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

from filter_lvis_photos import cham_diem

sys.stdout.reconfigure(encoding="utf-8")
THU_MUC = Path(__file__).resolve().parent
OUTPUT = THU_MUC / "output"
ANH = THU_MUC / "images" / "kaggle"
XEM = THU_MUC / "images" / "review"
FILE_MA = THU_MUC.parent / "ingredients" / "ingredient_ids.json"

TOI_DA_MOI_MA = 100   # mỗi mã lấy tối đa chừng này ảnh
KHAC_NHAU = 8         # hai ảnh khác nhau dưới 8/64 điểm thì coi là trùng
CANH_DAI = 1024       # thu nhỏ ảnh lớn để đỡ tốn ổ đĩa
HAT_GIONG = 42        # để ai chạy lại cũng ra cùng kết quả

# Xếp theo thứ tự ưu tiên: ảnh chụp thật ở siêu thị, chợ đứng trước.
# "nhan" là tên thư mục trong bộ ảnh -> mã nguyên liệu.
NGUON = [
    {"ten": "grocery", "kaggle": "mdsifatullahsheikh/grocery-image-classification-104-classes",
     "giay_phep": "Klasson 2019 + Freiburg Groceries 2016, xem bộ gốc", "bo_ban_sao": True,
     "nhan": {
         "Cabbage": "ing_bap_cai", "Garlic": "ing_toi", "Ginger": "ing_gung",
         "Papaya": "ing_du_du", "Passion-Fruit": "ing_chanh_day", "Mango": "ing_xoai",
         "Leek": "ing_boa_ro", "Aubergine": "ing_ca_tim", "Sweet-Potato": "ing_khoai_lang",
         "Asparagus": "ing_mang_tay", "Zucchini": "ing_bi_ngoi", "Red-Beet": "ing_cu_den",
         "rice": "ing_gao", "pasta": "ing_mi_y", "flour": "ing_bot_mi", "sugar": "ing_duong",
         "vinegar": "ing_giam", "honey": "ing_mat_ong"}},
    {"ten": "sea", "kaggle": "jingyazhang97/native-southeast-asian-produce-22-classes-v2",
     "giay_phep": "CC0 theo người đăng; một phần ảnh lấy từ web",
     "nhan": {
         "WaterSpinach": "ing_rau_muong", "Lemongrass": "ing_sa", "LongBean": "ing_dau_dua",
         "Shallots": "ing_hanh_tim", "RedChiliPepper": "ing_ot", "Basil": "ing_hung_que",
         "Cucumber": "ing_dua_leo", "GoldenMango": "ing_xoai", "GreenMango": "ing_xoai_xanh"}},
    {"ten": "meat", "kaggle": "andreanicolelaping/beef-goat-and-pork-meat-dataset",
     "giay_phep": "CC BY 4.0",
     "nhan": {"beef": "ing_thit_bo", "pork": "ing_thit_heo"}},
    {"ten": "fish", "kaggle": "theshahidul/bangladeshi-freshwater-fish-image-dataset-bff-15",
     "giay_phep": "CC BY 4.0",
     "nhan": {
         "SHOL": "ing_ca_loc", "KOI": "ing_ca_ro", "PANGAS": "ing_ca_basa",
         "GRASS CARP": "ing_ca_tram", "MIRROR CARP": "ing_ca_chep"}},
    {"ten": "seafood", "kaggle": "spencerholley/seafood-images",
     "giay_phep": "không ghi", "loc_mon_chin": True,
     "nhan": {"Shrimp": "ing_tom", "Salmon": "ing_ca_hoi", "Yellowfin_Tuna": "ing_ca_ngu"}},
    {"ten": "food51", "kaggle": "sunnyagarwal427444/food-ingredient-dataset-51",
     "giay_phep": "MIT theo người đăng",
     "nhan": {
         "Bitter Gourd": "ing_kho_qua", "Okra": "ing_dau_bap", "Sponge Gourd": "ing_muop",
         "Amaranth": "ing_rau_den", "Bottle Gourd": "ing_bau", "Beetroot": "ing_cu_den",
         "Peas": "ing_dau_ha_lan", "Spinach": "ing_cai_bo_xoi", "Eggplant": "ing_ca_tim",
         "Corn": "ing_bap", "Sweetpotato": "ing_khoai_lang", "Pumpkin": "ing_bi_do"}},
    {"ten": "spices", "kaggle": "albertnathaniel12/indonesian-spices-dataset",
     "giay_phep": "ODbL theo người đăng",
     "nhan": {
         "daun ketumbar": "ing_ngo_ri", "jahe": "ing_gung", "lengkuas": "ing_rieng",
         "kunyit": "ing_nghe", "daun jeruk": "ing_la_chanh", "bawang putih": "ing_toi",
         "asam jawa": "ing_me_chua", "bunga lawang": "ing_hoa_hoi", "kayu manis": "ing_que",
         "lada": "ing_tieu", "wijen": "ing_hat_me"}},
]

# Bộ hải sản lẫn nhiều món đã nấu, nên dùng CLIP để lọc như bước 2.
CON_SONG = ["a photo of raw shrimp", "a photo of a raw salmon fillet", "a photo of raw tuna",
            "a photo of raw seafood at a market"]
DA_NAU = ["a photo of a cooked seafood dish on a plate", "a photo of grilled fish",
          "a photo of a salad or pasta dish", "a photo of text or a recipe card",
          "a photo of a person", "a photo of food packaging"]


class FileQuaMang(io.RawIOBase):
    """Cho phép đọc từng đoạn của một file trên mạng như đọc file trong máy."""

    def __init__(self, url):
        self.goc = self.url = url
        self.do_dai = 0
        self.vi_tri = 0
        self._lay(0, 0)

    def _lay(self, dau, cuoi):
        """Đọc một đoạn. Mạng nghẽn thì đợi rồi thử lại, tối đa 6 lần."""
        for lan in range(6):
            try:
                yeu_cau = urllib.request.Request(self.url, headers={"Range": f"bytes={dau}-{cuoi}"})
                with urllib.request.urlopen(yeu_cau, timeout=30) as r:
                    d = r.read()
                    if len(d) != cuoi - dau + 1:
                        raise OSError("nhận thiếu dữ liệu")
                    self.url = r.geturl()
                    self.do_dai = int(r.headers["Content-Range"].split("/")[1])
                    return d
            except (OSError, http.client.HTTPException) as loi:
                cuoi_cung = loi
                self.url = self.goc  # link tải có thể đã hết hạn, xin lại link mới
                time.sleep(2 ** lan)
        # Không dùng OSError, để lỗi mạng không bị nhầm với ảnh hỏng rồi bị bỏ qua.
        raise RuntimeError(f"Mạng lỗi 6 lần liên tiếp ({cuoi_cung}). Hãy chạy lại script.")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.vi_tri

    def seek(self, buoc, tu=0):
        self.vi_tri = buoc + (0, self.vi_tri, self.do_dai)[tu]
        return self.vi_tri

    def readinto(self, b):
        if self.vi_tri >= self.do_dai:
            return 0
        cuoi = min(self.vi_tri + len(b), self.do_dai) - 1
        d = self._lay(self.vi_tri, cuoi)
        b[:len(d)] = d
        self.vi_tri += len(d)
        return len(d)


def mo_zip(kaggle):
    url = "https://www.kaggle.com/api/v1/datasets/download/" + kaggle
    return zipfile.ZipFile(io.BufferedReader(FileQuaMang(url), 1 << 18))


def dau_van_tay(anh):
    """Tóm ảnh thành 64 bit sáng/tối. Hai ảnh gần như giống nhau thì 64 bit gần như giống."""
    nho = anh.convert("L").resize((9, 8))
    p = nho.tobytes()
    return sum((p[y * 9 + x] > p[y * 9 + x + 1]) << (y * 8 + x) for y in range(8) for x in range(8))


def bo_anh_nhan_ban(z, ten):
    """Bộ grocery có ảnh xoay, cắt thêm từ ảnh gốc; file CSV của bộ cho biết ảnh nào."""
    if not any("/train/" in t for t in ten):
        return ten
    goc = next(n for n in z.namelist() if n.endswith("train.csv")).rsplit("/", 1)[0]
    with z.open(goc + "/train.csv") as f:
        nhan_ban = {goc + "/" + d["rel_path"]
                    for d in csv.DictReader(io.TextIOWrapper(f, "utf-8")) if d["is_aug"] == "1"}
    return [t for t in ten if t not in nhan_ban]


def lay_mot_nhan(viec):
    """Lấy ảnh của một thư mục nhãn: bỏ ảnh hỏng, ảnh trùng, dừng khi đủ số lượng."""
    nguon, nhan, ma = viec
    da_xong = ANH / f"{nguon['ten']}_{nhan.lower().replace(' ', '-')}.json"
    if da_xong.exists():
        return json.loads(da_xong.read_text(encoding="utf-8"))
    can = TOI_DA_MOI_MA * 2 if nguon.get("loc_mon_chin") else TOI_DA_MOI_MA
    z = mo_zip(nguon["kaggle"])
    ten = sorted(n for n in z.namelist()
                 if n.split("/")[-2:-1] == [nhan] and n.lower().endswith((".jpg", ".jpeg", ".png")))
    if nguon.get("bo_ban_sao"):
        ten = bo_anh_nhan_ban(z, ten)
    random.Random(HAT_GIONG).shuffle(ten)
    ra, da_co = [], []
    for t in ten:
        if len(ra) >= can:
            break
        try:
            anh = Image.open(io.BytesIO(z.read(t))).convert("RGB")
        except (OSError, zipfile.BadZipFile):
            continue
        if min(anh.size) < 150:
            continue
        van_tay = dau_van_tay(anh)
        if any((van_tay ^ v).bit_count() < KHAC_NHAU for v in da_co):
            continue
        da_co.append(van_tay)
        so = f"{nguon['ten']}_{nhan.lower().replace(' ', '-')}_{len(ra):03d}"
        anh.thumbnail((CANH_DAI, CANH_DAI))
        anh.save(ANH / f"{so}.jpg", quality=92)
        ra.append({"image_id": so, "ingredient_ids": ma, "source": nguon["kaggle"],
                   "license": nguon["giay_phep"], "source_file": t, "van_tay": van_tay,
                   "loc": bool(nguon.get("loc_mon_chin"))})
    da_xong.write_text(json.dumps(ra, ensure_ascii=False), encoding="utf-8")
    print(f"  {nguon['ten']}/{nhan}: {len(ra)} ảnh khác nhau trong {len(ten)}")
    return ra


def bang_mau(bang, ten_viet, cot=10, o=130):
    """Mỗi hàng một mã, 10 ảnh, để kiểm tra nhãn bằng mắt."""
    ma = sorted({d["ingredient_ids"] for d in bang})
    to = Image.new("RGB", (cot * o, len(ma) * (o + 14)), "white")
    but = ImageDraw.Draw(to)
    for y, m in enumerate(ma):
        nhom = [d for d in bang if d["ingredient_ids"] == m]
        but.text((2, y * (o + 14)), f"{m} ({len(nhom)})", fill="red")
        for x, d in enumerate(random.Random(HAT_GIONG).sample(nhom, min(cot, len(nhom)))):
            nho = Image.open(ANH / f"{d['image_id']}.jpg")
            nho.thumbnail((o - 4, o - 4))
            to.paste(nho, (x * o, y * (o + 14) + 13))
    to.save(XEM / "kaggle_samples.jpg", quality=88)


def main():
    with open(FILE_MA, encoding="utf-8") as f:
        ten_viet = {m["canonicalKey"]: m["nameVi"] for m in json.load(f)}
    viec = [(n, nhan, ma) for n in NGUON for nhan, ma in n["nhan"].items()]
    sai = {ma for _, _, ma in viec} - ten_viet.keys()
    assert not sai, f"Mã không có trong ingredient_ids.json: {sai}"
    ANH.mkdir(parents=True, exist_ok=True)
    XEM.mkdir(parents=True, exist_ok=True)

    print("Đang lấy ảnh từ Kaggle ...")
    with ThreadPoolExecutor(6) as nhom:
        bang = [d for ds in nhom.map(lay_mot_nhan, viec) for d in ds]

    can_loc = [d for d in bang if d["loc"]]
    cham_diem(can_loc, ANH, CON_SONG, DA_NAU)
    truoc = len(bang)
    bang = [d for d in bang if d.get("raw_score", 1) > 0.6]
    print("bỏ hải sản đã nấu:", truoc - len(bang))

    # Gộp các nguồn: nguồn ưu tiên trước, bỏ ảnh trùng giữa các nguồn, mỗi mã tối đa 100.
    giu, dem, da_co = [], Counter(), {}
    for d in bang:
        ma = d["ingredient_ids"]
        cu = da_co.setdefault(ma, [])
        if dem[ma] >= TOI_DA_MOI_MA or any((d["van_tay"] ^ v).bit_count() < KHAC_NHAU for v in cu):
            continue
        cu.append(d["van_tay"])
        dem[ma] += 1
        giu.append(d)

    OUTPUT.mkdir(exist_ok=True)
    cot = ["image_id", "ingredient_ids", "source", "license", "source_file"]
    with open(OUTPUT / "kaggle_photos.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cot, extrasaction="ignore")
        w.writeheader()
        w.writerows(giu)
    bang_mau(giu, ten_viet)

    print("GIỮ LẠI:", len(giu), "ảnh,", len(dem), "mã")
    print("số ảnh mỗi mã:", ", ".join(f"{ten_viet[m]} {n}" for m, n in dem.most_common()))
    with open(OUTPUT / "lvis_photos.csv", encoding="utf-8-sig") as f:
        lvis = {m for d in csv.DictReader(f) for m in d["ingredient_ids"].split()}
    print("CỘNG VỚI LVIS:", len(lvis | dem.keys()), "trên", len(ten_viet), "mã có ảnh")


if __name__ == "__main__":
    main()
