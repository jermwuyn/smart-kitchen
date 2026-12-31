"""T24: tìm cách lấy lại những món model ảnh bỏ sót trong cảnh nhiều món. CHỈ dùng tập val.

Thử hai cách:
  A. giảm độ mạnh của LoRA (trung hòa giữa bản gốc hay kể thừa và bản đã học hay bỏ sót)
  B. giữ nguyên LoRA, nhìn lại lần hai bằng model gốc và chỉ nhận món được xác nhận trên ngưỡng
Ảnh Kaggle val chỉ có một món nên món thêm ở đó chắc chắn là sai; ảnh LVIS val dùng để đo món tìm lại được,
bằng nhãn gốc của LVIS (bỏ các nhãn do model tự bù, vì chúng được tạo bằng chính câu hỏi xác nhận này).
"""
import json
import random
import sys
import time
from pathlib import Path

from PIL import Image

DAY = Path(__file__).resolve().parent
GOC = DAY.parent.parent
sys.path[:0] = [str(GOC), str(DAY)]
from evaluate_vision import OUTPUT, doc, file_anh  # noqa: E402

from ai_service.ingredients import ma_tu_ten_anh  # noqa: E402
from ai_service.vision_model import VisionModel  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    phia = {r["image"]: r["split"] for r in doc(DAY / "split_photos.csv")}
    that, don = [], []
    for r in doc(OUTPUT / "photo_labels.csv"):
        if phia.get(r["image"]) == "val":
            ma = {ma_tu_ten_anh(x.split("|")[0]) for x in r["items"].split(";")}
            bu = set(r["added_ids"].split())
            (that if r["image"].startswith("lvis/") else don).append((r["image"], ma - bu, bu))
    mau = that + random.Random(1).sample(don, min(len(don), 100))
    anh = {t: Image.open(file_anh(t)).convert("RGB") for t, _, _ in mau}
    m = VisionModel({"photo": GOC / "models" / "photo_lora"})

    def tinh(ten, doan):
        can = co = 0
        thua_don = thua_that = co_don = 0
        for t, dung, bu in mau:
            g = doan[t]
            if t.startswith("lvis/"):
                can += len(dung)
                co += len(g & dung)
                thua_that += len(g - dung - bu)
            else:
                thua_don += len(g - dung)
                co_don += len(g & dung)
        n = len(mau) - len(that)
        print(f"{ten:34} cảnh thật: thấy {co}/{can} = {co / can:.3f}, ngoài nhãn {thua_that} | "
              f"ảnh một món: thấy {co_don}/{n}, thừa {thua_don}", flush=True)

    ghi, goc_doan = {}, None
    for do_manh in (1.0, 0.75, 0.5):
        m.gop(None)
        for lop in m.model.modules():
            if hasattr(lop, "set_scale") and hasattr(lop, "lora_A"):
                lop.set_scale("photo", do_manh)
        t0, doan = time.time(), {}
        for t, _, _ in mau:
            doan[t] = {x["ingredient_id"] for x in m.doc_anh([anh[t]], "photo")[0]} - {None}
        tinh(f"A. LoRA mạnh {do_manh}", doan)
        print(f"   {(time.time() - t0) / len(mau):.2f} giây mỗi ảnh")
        goc_doan = goc_doan or doan
    t0 = time.time()
    them = {t: m.nhin_lai(anh[t], goc_doan[t]) for t, _, _ in mau}
    print(f"nhìn lại: {(time.time() - t0) / len(mau):.2f} giây mỗi ảnh")
    for ng in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98):
        tinh(f"B. nhìn lại, xác nhận >= {ng}",
             {t: goc_doan[t] | {x["ingredient_id"] for x in them[t] if x["yes"] >= ng} for t in goc_doan})
        tinh(f"B2. như trên, chỉ khi đã thấy >= 2",
             {t: goc_doan[t] | {x["ingredient_id"] for x in them[t] if x["yes"] >= ng and len(goc_doan[t]) > 1}
              for t in goc_doan})
    for t, dung, bu in mau:
        ghi[t] = {"label": sorted(dung), "added_by_model": sorted(bu), "trained": sorted(goc_doan[t]),
                  "second_look": [[x["ingredient_id"], round(x["yes"], 3), round(x["p"] or 0, 3)] for x in them[t]]}
    (DAY / "results").mkdir(exist_ok=True)
    (DAY / "results" / "photo_recall_val.json").write_text(json.dumps(ghi, ensure_ascii=False, indent=1),
                                                            encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
