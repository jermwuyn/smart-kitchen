"""T32, bước 2: tải ảnh LVIS đã chọn ở bước 1 rồi lọc bằng CLIP.

CLIP là model chấm xem một ảnh và một câu mô tả có hợp nhau không. Ở đây nó so mỗi
ảnh với hai nhóm câu: "nguyên liệu" và "không phải nguyên liệu". Không cần train gì.

Chạy SAU select_lvis_photos.py, ở thư mục gốc của repo:
  python data/training/filter_lvis_photos.py
Kết quả: data/training/output/lvis_photos.csv        ảnh giữ lại
         data/training/output/lvis_removed_photos.csv ảnh bị bỏ, kèm điểm
         data/training/images/review/*.jpg            ảnh ghép để xem nhanh bằng mắt
"""
import csv
import json
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

sys.stdout.reconfigure(encoding="utf-8")
THU_MUC = Path(__file__).resolve().parent
OUTPUT = THU_MUC / "output"
ANH = THU_MUC / "images" / "lvis"
XEM = THU_MUC / "images" / "review"
FILE_MA = THU_MUC.parent / "ingredients" / "ingredient_ids.json"
MODEL = "openai/clip-vit-base-patch32"
KHO_ANH = ["http://images.cocodataset.org/", "https://s3.amazonaws.com/images.cocodataset.org/"]

LA_NGUYEN_LIEU = [
    "a photo of raw vegetables or fruit",
    "a photo of groceries on a kitchen counter",
    "a photo of food inside an open refrigerator",
    "a photo of a market stall with fresh produce",
    "a photo of raw meat, fish or eggs",
    "a photo of whole ingredients on a cutting board",
]
KHONG_PHAI = [
    "a photo of a cooked meal on a plate",
    "a photo of a salad or pasta dish",
    "a photo of a pizza, burger or sandwich",
    "a photo of a lunch box with prepared food",
    "a photo of a person",
    "a photo of a toy, drawing or advertisement",
    "a photo of a pet",
    "a photo of a room or a street",
]
NGUONG = 0.6  # điểm "nguyên liệu" phải trên mức này
MOI_LUOT = 64  # số ảnh chấm cùng lúc


def tai_anh(dong):
    """Tải một ảnh nếu máy chưa có. Chạy lại script thì chỉ tải phần còn thiếu."""
    dich = ANH / f"{dong['image_id']}.jpg"
    if dich.exists():
        return True
    tam = dich.with_suffix(".part")
    for kho in KHO_ANH:
        try:
            with urllib.request.urlopen(dong["url"].replace(KHO_ANH[0], kho), timeout=30) as r:
                tam.write_bytes(r.read())
            tam.replace(dich)
            return True
        except OSError:
            continue
    return False


def cham_diem(bang, thu_muc=ANH, dung=LA_NGUYEN_LIEU, sai=KHONG_PHAI):
    """Ghi vào mỗi dòng điểm raw_score: ảnh giống nhóm câu `dung` hơn nhóm `sai` đến đâu."""
    may = "cuda" if torch.cuda.is_available() else "cpu"
    print("Chấm điểm bằng CLIP trên", may)
    model = CLIPModel.from_pretrained(MODEL).to(may).eval()
    xu_ly = CLIPProcessor.from_pretrained(MODEL)
    cau = dung + sai
    for i in range(0, len(bang), MOI_LUOT):
        nhom = bang[i:i + MOI_LUOT]
        anh = [Image.open(thu_muc / f"{d['image_id']}.jpg").convert("RGB") for d in nhom]
        vao = xu_ly(text=cau, images=anh, return_tensors="pt", padding=True).to(may)
        with torch.no_grad():
            xac_suat = model(**vao).logits_per_image.softmax(dim=1)
        # cộng xác suất của các câu thuộc nhóm `dung`
        for d, diem in zip(nhom, xac_suat[:, :len(dung)].sum(dim=1).tolist()):
            d["raw_score"] = round(diem, 3)
        if i // MOI_LUOT % 10 == 0:
            print(f"  {min(i + MOI_LUOT, len(bang))}/{len(bang)}")


def ghep_anh(bang, ten_file, cot=10, o=150):
    """Ghép nhiều ảnh nhỏ thành một ảnh lớn để xem nhanh."""
    if not bang:
        return
    hang = -(-len(bang) // cot)
    to = Image.new("RGB", (cot * o, hang * (o + 16)), "white")
    but = ImageDraw.Draw(to)
    for i, d in enumerate(bang):
        x, y = i % cot * o, i // cot * (o + 16)
        nho = Image.open(ANH / f"{d['image_id']}.jpg").convert("RGB")
        nho.thumbnail((o - 4, o - 4))
        to.paste(nho, (x, y))
        but.text((x + 2, y + o), f"{d['raw_score']:.2f} {d['image_id']}", fill="black")
    to.save(XEM / ten_file, quality=88)


def ghi_csv(ten_file, bang):
    cot = ["image_id", "ingredient_ids", "has_fridge", "raw_score", "license", "url"]
    with open(OUTPUT / ten_file, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cot)
        w.writeheader()
        w.writerows(bang)


def main():
    with open(FILE_MA, encoding="utf-8") as f:
        ten_viet = {m["canonicalKey"]: m["nameVi"] for m in json.load(f)}
    with open(OUTPUT / "lvis_candidates.csv", encoding="utf-8-sig") as f:
        bang = list(csv.DictReader(f))
    ANH.mkdir(parents=True, exist_ok=True)
    XEM.mkdir(parents=True, exist_ok=True)

    print("Đang tải", len(bang), "ảnh (ảnh nào có rồi thì bỏ qua) ...")
    with ThreadPoolExecutor(16) as nhom:
        co_anh = list(nhom.map(tai_anh, bang))
    bang = [d for d, ok in zip(bang, co_anh) if ok]
    print("tải được:", len(bang), "| lỗi:", co_anh.count(False))

    cham_diem(bang)
    bang.sort(key=lambda d: -d["raw_score"])
    giu = [d for d in bang if d["raw_score"] > NGUONG]
    bo = [d for d in bang if d["raw_score"] <= NGUONG]
    ghi_csv("lvis_photos.csv", sorted(giu, key=lambda d: int(d["image_id"])))
    ghi_csv("lvis_removed_photos.csv", bo)

    # Sát ngưỡng là chỗ CLIP dễ sai nhất, nên ghép riêng ra để xem.
    ghep_anh(giu[-60:], "kept_near_threshold.jpg")
    ghep_anh(bo[:60], "removed_near_threshold.jpg")

    dem = Counter(m for d in giu for m in d["ingredient_ids"].split())
    print("GIỮ LẠI:", len(giu), "| BỎ:", len(bo), "| số mã:", len(dem))
    print("ảnh có từ 2 món trở lên:", sum(" " in d["ingredient_ids"] for d in giu))
    print("ảnh có tủ lạnh:", sum(d["has_fridge"] == "True" for d in giu))
    print("số ảnh mỗi mã:", ", ".join(f"{ten_viet[m]} {n}" for m, n in dem.most_common()))


if __name__ == "__main__":
    main()
