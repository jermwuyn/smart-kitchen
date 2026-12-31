"""T16: dạy multilingual-e5-small ghép tên nguyên liệu với mã, rồi so với rapidfuzz.

Mỗi lượt đưa vào các cặp tên cùng mã; model học kéo hai tên cùng mã lại gần, đẩy tên khác mã
(kể cả dầu gội, bia, kẹo) ra xa. Tên được làm nhiễu nhẹ để quen chữ in sai trên hóa đơn.

Chạy ở thư mục gốc của repo:  python data/training/train_name_matcher.py   (thêm --eval để chỉ đo)
Kết quả: models/name_matcher/ và data/evaluation/results/name_matcher.json
"""
import argparse
import csv
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from rapidfuzz import fuzz, process
from sklearn.linear_model import LogisticRegression

GOC = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(GOC))
from ai_service.ingredients import chuan_hoa_ten  # noqa: E402
from ai_service.name_matcher import MaHoa, NameMatcher  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
DANH_GIA = GOC / "data" / "evaluation"
RA = GOC / "models" / "name_matcher"
GOC_MODEL = "intfloat/multilingual-e5-small"
MAY = "cuda" if torch.cuda.is_available() else "cpu"
NHAN = ("coop select", "vissan", "dalat", "loai 1", "nhap khau", "sach", "tuoi", "dac biet", "viet nam", "cao cap")


def doc(ten):
    with open(DANH_GIA / ten, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def nhieu(t, rng):
    """Làm sai nhẹ: thiếu/lẫn một chữ cái, thêm nhãn hiệu, đổi thứ tự."""
    t = chuan_hoa_ten(t)
    if rng.random() < 0.25 and len(t) > 5:
        i = rng.randrange(1, len(t) - 1)
        t = t[:i] + rng.choice(["", t[i] * 2, rng.choice("aeiounhtc")]) + t[i + 1:]
    if rng.random() < 0.2:
        t = f"{t} {rng.choice(NHAN)}"
    if rng.random() < 0.1 and " " in t:
        t = re.sub(r"(\w) (\w)", r"\1\2", t, count=1)
    return t


def day(train, epochs, lr):
    rng = random.Random(42)
    torch.manual_seed(42)
    m = MaHoa(GOC_MODEL, MAY)
    theo = defaultdict(list)
    for t, ma in train:
        theo[ma].append(t)
    khong = theo.pop("", [])
    cac = list(theo)
    opt = torch.optim.AdamW(m.model.parameters(), lr=lr, weight_decay=0.01)
    BUOC = 40
    lich = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * BUOC, pct_start=0.1)
    m.model.train()
    t0 = time.time()
    for e in range(epochs):
        cong = 0
        for _ in range(BUOC):
            chon = rng.sample(cac, 96)  # mỗi mã một cặp, nên tên hiếm và tên phổ biến được học như nhau
            a, b = [], []
            for ma in chon:
                x, y = (rng.sample(theo[ma], 2) if len(theo[ma]) > 1 else theo[ma] * 2)
                a.append(nhieu(x, rng))
                b.append(nhieu(y, rng))
            am = [nhieu(x, rng) for x in rng.sample(khong, 48)]  # tên không phải nguyên liệu
            va, vb = m.tinh(a), m.tinh(b + am)
            s = va @ vb.T / 0.05
            nh = torch.arange(len(a), device=s.device)
            loss = (torch.nn.functional.cross_entropy(s, nh)
                    + torch.nn.functional.cross_entropy(s[:, :len(a)].T, nh)) / 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.model.parameters(), 1.0)
            opt.step()
            lich.step()
            opt.zero_grad()
            cong += loss.item()
        print(f"vòng {e + 1}/{epochs} loss {cong / BUOC:.3f} {time.time() - t0:.0f}s", flush=True)
    m.model.eval()
    RA.mkdir(parents=True, exist_ok=True)
    m.model.save_pretrained(RA)
    m.tok.save_pretrained(RA)


def hieu_chinh(nm, val):
    """Chọn trọng số chữ và học cách đổi điểm thành xác suất đúng, chỉ dùng tập val."""
    ten, that = [t for t, _ in val], [m for _, m in val]
    tot = None
    for w in (0, 0.1, 0.2, 0.3, 0.5, 0.8):
        ma, x = nm.dac_trung(ten, w)
        y = np.array([a == b for a, b in zip(ma, that)])
        tb, dl = x.mean(0), x.std(0) + 1e-6
        lr = LogisticRegression(C=1.0).fit((x - tb) / dl, y)
        p = lr.predict_proba((x - tb) / dl)[:, 1]
        for nguong in (0.3, 0.4, 0.5):
            dung = np.mean([(a if q >= nguong else "") == b for a, q, b in zip(ma, p, that)])
            if tot is None or dung > tot[0] + 1e-9:
                tot = (dung, {"w": w, "mean": tb.tolist(), "std": dl.tolist(), "coef": lr.coef_[0].tolist(),
                              "bias": float(lr.intercept_[0]), "min_accept": nguong})
    print("val đúng", round(tot[0], 4), "w", tot[1]["w"], "ngưỡng nhận", tot[1]["min_accept"])
    return tot[1]


def do(nm, bo):
    ten, that = [t for t, _ in bo], [m for _, m in bo]
    kq = nm.match(ten)
    doan = [k["ingredient_id"] or "" for k in kq]
    co = [i for i, m in enumerate(that) if m]
    kh = [i for i, m in enumerate(that) if not m]
    chac = [i for i, k in enumerate(kq) if k["ingredient_id"] and k["confidence"] >= 0.75]
    tb = lambda ds: round(float(np.mean(ds)), 4) if len(ds) else None  # noqa: E731
    sai = [(ten[i], that[i], doan[i], kq[i]["confidence"]) for i in range(len(ten)) if doan[i] != that[i]]
    return {"names": len(ten), "accuracy": tb([a == b for a, b in zip(doan, that)]),
            "with_id_correct": tb([doan[i] == that[i] for i in co]),
            "non_ingredient_rejected": tb([not doan[i] for i in kh]),
            "auto_accept_share": tb([i in set(chac) for i in range(len(ten))]),
            "auto_accept_precision": tb([doan[i] == that[i] for i in chac])}, sai


def rapidfuzz_so(ds_ten, ds_ma, val, bo):
    """Cách cũ trong SRS: chỉ rapidfuzz, ngưỡng nhận cũng chọn trên val."""
    khoa = [chuan_hoa_ten(t) for t in ds_ten]

    def cham(b):
        s = process.cdist([chuan_hoa_ten(t) for t, _ in b], khoa, scorer=fuzz.token_set_ratio, workers=-1)
        return [(ds_ma[j], s[i, j]) for i, j in enumerate(s.argmax(1))]
    v = cham(val)
    ng = max(range(40, 100, 3), key=lambda n: sum((m if d >= n else "") == b for (m, d), (_, b) in zip(v, val)))
    k = [(m if d >= ng else "") for m, d in cham(bo)]
    return {"accuracy": round(float(np.mean([a == b for a, (_, b) in zip(k, bo)])), 4),
            "with_id_correct": round(float(np.mean([a == b for a, (_, b) in zip(k, bo) if b])), 4)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--eval", action="store_true")
    a = p.parse_args()
    phan = defaultdict(list)
    for r in doc("split_names.csv"):
        phan[r["split"]].append((r["raw_name"], r["ingredient_id"]))
        phan[r["split"], r["source"]].append((r["raw_name"], r["ingredient_id"]))
    train = phan["train"]
    if not a.eval:
        day(train, a.epochs, a.lr)
    ten, ma = [t for t, _ in train], [m for _, m in train]
    (RA / "index.json").write_text(json.dumps({"names": ten, "ids": ma}, ensure_ascii=False), encoding="utf-8")
    (RA / "calibration.json").write_text("{}", encoding="utf-8")
    nm = NameMatcher(RA, MAY)
    nm.hc = hieu_chinh(nm, phan["val"])
    (RA / "calibration.json").write_text(json.dumps(nm.hc, indent=1), encoding="utf-8")
    tay = [(r["raw_name"], r["ingredient_id"]) for r in doc("ingredient_names.csv")]
    kq = {}
    for ten_bo, bo in (("hand_typed", tay), ("receipt_lines", phan["test", "receipt"]),
                       ("recipe_product_names", phan["test", "recipe"] + phan["test", "product"])):
        so, sai = do(nm, bo)
        kq[ten_bo] = {"model": so, "rapidfuzz_only": rapidfuzz_so(ten, ma, phan["val"], bo), "errors": sai}
        print(ten_bo, json.dumps(so), "| rapidfuzz", kq[ten_bo]["rapidfuzz_only"], "| sai", len(sai))
    t0 = time.time()
    for t, _ in tay[:50]:
        nm.match([t])
    kq["ms_per_name"] = round((time.time() - t0) / 50 * 1000, 1)
    print("ms/tên", kq["ms_per_name"])
    (DANH_GIA / "results").mkdir(exist_ok=True)
    (DANH_GIA / "results" / "name_matcher.json").write_text(
        json.dumps(kq, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
