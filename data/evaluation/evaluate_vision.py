"""Đo model đọc hóa đơn (T14) và model ảnh nguyên liệu (T15) trên bộ kiểm tra cố định của T13.

  python data/evaluation/evaluate_vision.py receipt --lora models/receipt_lora
  python data/evaluation/evaluate_vision.py photo   --lora models/photo_lora
  bỏ --lora để đo model gốc chưa học; --split val khi cần chọn ngưỡng

Hóa đơn: một dòng đồ ăn được tính đúng khi tên đọc giống ít nhất 80% ký tự và đúng số lượng.
Ảnh: tính theo mã nguyên liệu. Món "không bắt buộc" (mờ, bị che) có hay không đều không tính lỗi.
Kết quả chi tiết: data/evaluation/results/<việc>_<tên bản>_<split>.json
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

from PIL import Image
from rapidfuzz import fuzz

DAY = Path(__file__).resolve().parent
GOC = DAY.parent.parent
sys.path.insert(0, str(GOC))
from ai_service.ingredients import bo_dau, ma_tu_ten_anh  # noqa: E402
from ai_service.vision_model import VisionModel  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ANH = GOC / "data" / "training" / "images"
OUTPUT = GOC / "data" / "training" / "output"


def doc(file):
    with open(file, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def file_anh(ten):
    nguon, t = ten.split("/", 1)
    return ANH / "lvis" / f"{int(t)}.jpg" if nguon == "lvis" else ANH / "kaggle" / f"{t}.jpg"


def cham_hoa_don(dung, doan):
    """Ghép từng dòng đoán với một dòng đúng giống nhất. Trả về (đúng tên, đúng cả số lượng, dư)."""
    con, ten, du_so = list(range(len(doan))), 0, 0
    for d in dung:
        diem = [(fuzz.ratio(bo_dau(d["name"]), bo_dau(doan[j]["name"])), j) for j in con]
        if diem and max(diem)[0] >= 80:
            _, j = max(diem)
            con.remove(j)
            ten += 1
            du_so += abs(doan[j]["quantity"] - d["quantity"]) < 0.011
    return ten, du_so, len(con)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("viec", choices=["receipt", "photo"])
    p.add_argument("--lora")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=4)
    a = p.parse_args()
    mau = []
    if a.viec == "receipt":
        phia = {r["id"]: r["split"] for r in doc(DAY / "split_receipts.csv")}
        for x in open(OUTPUT / "receipt_labels.jsonl", encoding="utf-8"):
            r = json.loads(x)
            if phia[r["id"]] == a.split:
                mau.append({"image": r["id"], "path": ANH / "receipts" / f"{r['id']}.jpg", "items": r["items"]})
    elif a.split == "test":
        for r in doc(DAY / "photo_answers.csv"):
            mau.append({"image": r["image"], "path": file_anh(r["image"]),
                        "need": r["required_ids"].split(), "ok": r["optional_ids"].split()})
    else:
        phia = {r["image"]: r["split"] for r in doc(DAY / "split_photos.csv")}
        for r in doc(OUTPUT / "photo_labels.csv"):
            if phia.get(r["image"]) == a.split:
                mau.append({"image": r["image"], "path": file_anh(r["image"]), "ok": [],
                            "need": [ma_tu_ten_anh(x.split("|")[0]) for x in r["items"].split(";")]})
    mau = mau[:a.limit or None]
    m = VisionModel({a.viec: a.lora} if a.lora else None)

    kq, t0 = [], time.time()
    for i in range(0, len(mau), a.batch):
        lo = mau[i:i + a.batch]
        for s, r in zip(lo, m.doc_anh([Image.open(s["path"]) for s in lo], a.viec)):
            kq.append({**{k: v for k, v in s.items() if k != "path"}, "pred": r})
        if i // a.batch % 10 == 0:
            print(i + len(lo), "/", len(mau), f"{time.time() - t0:.0f}s", flush=True)
    # Thời gian thật khi người dùng gửi từng ảnh một
    giay = []
    for s in mau[:: max(1, len(mau) // 15)][:15]:
        t = time.time()
        m.doc_anh([Image.open(s["path"])], a.viec)
        giay.append(time.time() - t)
    giay.sort()

    tt = {"task": a.viec, "lora": a.lora, "split": a.split, "images": len(mau),
          "latency_median_s": round(giay[len(giay) // 2], 2), "latency_max_s": round(giay[-1], 2)}
    if a.viec == "receipt":
        dung = ten = so = du = du_phi = trong_ok = trong = 0
        for r in kq:
            that = [x for x in r["items"] if x["type"] == "food"]
            bo = [x["name"] for x in r["items"] if x["type"] != "food"]
            t, s, d = cham_hoa_don(that, r["pred"])
            dung, ten, so, du = dung + len(that), ten + t, so + s, du + d
            du_phi += sum(any(fuzz.ratio(bo_dau(b), bo_dau(x["name"])) >= 80 for b in bo) for x in r["pred"])
            if not that:
                trong, trong_ok = trong + 1, trong_ok + (not r["pred"])
        tt.update(food_lines=dung, name_recall=round(ten / dung, 4), line_accuracy=round(so / dung, 4),
                  extra_lines=du, precision=round(ten / max(1, ten + du), 4), non_food_taken=du_phi,
                  empty_receipts=trong, empty_correct=trong_ok)
    else:
        for nhom, loc in (("all", ""), ("real_scene", "lvis/"), ("single_item", "kaggle/")):
            can = co = sai = la = 0
            for r in kq:
                if not r["image"].startswith(loc):
                    continue
                doan = {x["ingredient_id"] for x in r["pred"]}
                la += None in doan
                doan.discard(None)
                can += len(r["need"])
                co += len(doan & set(r["need"]))
                sai += len(doan - set(r["need"]) - set(r["ok"]))
            tt[nhom] = {"items": can, "recall": round(co / max(1, can), 4),
                        "precision": round(co / max(1, co + sai), 4), "wrong_items": sai}
    print(json.dumps(tt, ensure_ascii=False, indent=1))
    ra = DAY / "results"
    ra.mkdir(exist_ok=True)
    ten = f"{a.viec}_{Path(a.lora).name if a.lora else 'base'}_{a.split}.json"
    (ra / ten).write_text(json.dumps({"summary": tt, "details": kq}, ensure_ascii=False, indent=1),
                          encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
