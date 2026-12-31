"""Học cách đổi xác suất của model ảnh thành xác suất đúng thật, từ kết quả trên tập val.

Chạy sau:  python data/evaluation/evaluate_vision.py receipt --lora models/receipt_lora --split val
Rồi:       python data/evaluation/calibrate_vision.py receipt
Ghi vào models/<việc>_lora/calibration.json, pipeline tự đọc.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz
from sklearn.linear_model import LogisticRegression

GOC = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(GOC))
from ai_service.ingredients import bo_dau  # noqa: E402


def main():
    viec = sys.argv[1]
    kq = json.loads((GOC / f"data/evaluation/results/{viec}_{viec}_lora_val.json").read_text(encoding="utf-8"))
    x, y = [], []
    for r in kq["details"]:
        for d in r["pred"]:
            if d["p"] is None or (viec == "photo" and d["ingredient_id"] is None):
                continue
            if viec == "receipt":
                dung = any(i["type"] == "food" and fuzz.ratio(bo_dau(i["name"]), bo_dau(d["name"])) >= 80
                           and abs(i["quantity"] - d["quantity"]) < 0.011 for i in r["items"])
            else:
                dung = d["ingredient_id"] in r["need"]
            p = min(max(d["p"], 1e-4), 1 - 1e-4)
            x.append([math.log(p / (1 - p))])
            y.append(dung)
    # Mức bỏ: thử các mức, giữ mức cho (món đúng - món sai) lớn nhất trên val
    tho = [1 / (1 + math.exp(-v[0])) for v in x]
    muc = max((0, .02, .05, .1, .15, .2, .25, .3, .35, .4, .5),
              key=lambda n: (sum((1 if d else -1) for t, d in zip(tho, y) if t >= n), -n))
    if len(set(y)) < 2:
        sys.exit("Tập val chưa đủ câu đúng và câu sai để học")
    m = LogisticRegression().fit(x, y)
    a, b = float(m.coef_[0][0]), float(m.intercept_[0])
    p = m.predict_proba(x)[:, 1]
    y = np.array(y)
    (GOC / "models" / f"{viec}_lora" / "calibration.json").write_text(json.dumps({"a": a, "b": b, "drop_raw": muc}), encoding="utf-8")
    print(f"{viec}: {len(y)} món, đúng {y.mean():.3f}, a={a:.3f} b={b:.3f}, bỏ món có xác suất thô < {muc}")
    print(f"độ chắc >= 0.75: {(p >= .75).mean():.2f} số món, trong đó đúng {y[p >= .75].mean():.3f}")


if __name__ == "__main__":
    main()
