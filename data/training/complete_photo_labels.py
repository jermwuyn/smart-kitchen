"""T32, bước 5b: bù nhãn còn thiếu cho ảnh LVIS bằng Qwen3.5-2B chưa học thêm.

LVIS không khoanh hết mọi món (có tủ lạnh đầy đồ mà chỉ ghi "sữa"). Nếu dạy bằng nhãn thiếu,
model sẽ học thói quen bỏ sót. Script hỏi model gốc hai lần:
  1. "Trong ảnh có những gì?" -> các món LVIS chưa ghi thành ứng viên;
  2. hỏi riêng từng ứng viên "có thấy rõ X không?", chỉ nhận khi model chắc trên NGUONG.
Hỏi hai lần vì lần đầu model đôi khi đoán bừa, nhất là khi ảnh lạ.

Chạy ở thư mục gốc của repo:  python data/training/complete_photo_labels.py
Đứt giữa chừng thì chạy lại, ảnh đã xong được bỏ qua (images/photo_label_cache.jsonl).
Kết quả: data/training/output/photo_labels.csv (image, items "tên tiếng Anh|số lượng;...", added_ids)
"""
import csv
import json
import sys
import time
from pathlib import Path

from PIL import Image

THU_MUC = Path(__file__).resolve().parent
sys.path.insert(0, str(THU_MUC.parent.parent))
from ai_service.ingredients import ma_tu_ten_anh, tu_dien  # noqa: E402
from ai_service.vision_model import VisionModel, thu_nho  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUTPUT = THU_MUC / "output"
ANH = THU_MUC / "images" / "lvis"
DEM = THU_MUC / "images" / "photo_label_cache.jsonl"
NGUONG = 0.9
MOI_LUOT = 6
HOI = ("Look at the photo and list the raw food ingredients and grocery items that are clearly visible.\n"
       "Answer with one English name per line and nothing else. Example answer:\nbanana\ngreen apple\nbroccoli")


def doc(file):
    with open(file, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def xac_nhan(m, cap):
    """Xác suất model trả lời "Yes" cho từng cặp (ảnh, tên)."""
    torch = m.torch
    yes, no = (m.xu_ly.tokenizer.encode(t, add_special_tokens=False)[0] for t in ("Yes", "No"))
    ra = []
    for i in range(0, len(cap), 12):
        tn = [[{"role": "user", "content": [
            {"type": "image", "image": a},
            {"type": "text", "text": f"Is there real {t} clearly visible in this photo? Answer Yes or No."}]}]
            for a, t in cap[i:i + 12]]
        vao = m.dau_vao(tn).to(m.may)
        with torch.inference_mode():
            cuoi = m.model(**vao, logits_to_keep=1).logits[:, -1].float()
        ra += torch.softmax(cuoi[:, [yes, no]], -1)[:, 0].tolist()
    return ra


def main():
    dem = {}
    for r in doc(OUTPUT / "lvis_item_counts.csv"):
        dem.setdefault(r["image_id"], {})[r["ingredient_id"]] = int(r["count"])
    anh = [r for r in doc(OUTPUT / "lvis_photos.csv")]
    xong = {}
    if DEM.exists():
        for x in open(DEM, encoding="utf-8"):
            r = json.loads(x)
            xong[r["id"]] = r
    con = [r for r in anh if r["image_id"] not in xong]
    print("Còn", len(con), "ảnh", flush=True)
    if con:
        m = VisionModel()
    t0 = time.time()
    for i in range(0, len(con), MOI_LUOT):
        lo = con[i:i + MOI_LUOT]
        hinh = [thu_nho(Image.open(ANH / f"{int(r['image_id'])}.jpg"), "photo") for r in lo]
        tl = m.hoi([[{"role": "user", "content": [{"type": "image", "image": h}, {"type": "text", "text": HOI}]}]
                    for h in hinh], toi_da=110)
        cap, cho = [], []
        for r, h, (chu, _) in zip(lo, hinh, tl):
            xong[r["image_id"]] = {"id": r["image_id"], "added": {}, "raw": chu}
            for ma in sorted({ma_tu_ten_anh(x) for x in chu.splitlines()[:25]} - {None}):
                if ma not in r["ingredient_ids"].split():
                    cap.append((h, tu_dien()[ma]["nameEn"]))
                    cho.append((r["image_id"], ma))
        for (a, ma), p in zip(cho, xac_nhan(m, cap)):
            xong[a]["added"][ma] = round(p, 3)
        with open(DEM, "a", encoding="utf-8") as f:
            for r in lo:
                f.write(json.dumps(xong[r["image_id"]], ensure_ascii=False) + "\n")
        if i // MOI_LUOT % 10 == 0:
            print(i + len(lo), "/", len(con), f"{time.time() - t0:.0f}s", flush=True)

    td, tong = tu_dien(), 0
    with open(OUTPUT / "photo_labels.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "items", "added_ids"])
        for r in anh:
            mon = [(td[ma]["nameEn"], min(dem.get(r["image_id"], {}).get(ma, 1), 20))
                   for ma in r["ingredient_ids"].split()]
            them = [ma for ma, p in xong[r["image_id"]]["added"].items() if p >= NGUONG]
            tong += len(them)
            mon += [(td[ma]["nameEn"], "?") for ma in them]
            w.writerow(["lvis/" + r["image_id"], ";".join(f"{a}|{b}" for a, b in mon), " ".join(them)])
        for r in doc(OUTPUT / "kaggle_photos.csv"):
            w.writerow(["kaggle/" + r["image_id"], td[r["ingredient_ids"]]["nameEn"] + "|?", ""])
    print("Bù thêm", tong, "nhãn cho", len(anh), "ảnh LVIS")


if __name__ == "__main__":
    main()
