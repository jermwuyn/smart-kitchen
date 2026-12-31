"""T17: học Word2Vec từ công thức, ghép với EmbeddingGemma 2, rồi học cách chấm điểm món thay thế.

Bảng soạn tay được chia theo nguyên liệu bị thiếu: 60% để học trọng số, 15% chọn ngưỡng, 25% để thi.
Khi thi, model KHÔNG được nhìn bảng, nên con số cho biết nó đoán tốt cỡ nào với cặp chưa có trong bảng.

Chạy ở thư mục gốc của repo:  python data/training/train_substitution.py
Kết quả: models/substitution/ và data/evaluation/results/substitution.json
"""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression

GOC = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(GOC))
from ai_service.ingredients import tu_dien  # noqa: E402
from ai_service.substitution import Substituter, dac_trung, doc_bang  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RA = GOC / "models" / "substitution"
DANH_GIA = GOC / "data" / "evaluation"


def dai_1(v):
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype("float32")


def phan(ma):
    h = int(hashlib.md5(ma.encode()).hexdigest(), 16) % 100
    return "test" if h < 25 else "val" if h < 40 else "train"


def doc_mon():
    with open(DANH_GIA / "split_recipes.csv", encoding="utf-8-sig", newline="") as f:
        chia = {r["dish_id"]: r["split"] for r in csv.DictReader(f)}
    mon = {"train": [], "val": [], "test": []}
    with open(GOC / "data/training/output/recipe_ingredients.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            mon[chia[r["dish_id"]]].append(r["ingredient_ids"].split())
    return mon


def de_thi(mon, bang, phan_nao, n, rng, co_dap_an=True):
    """Bếp giả lập: món thật trong tập giữ riêng, thiếu 1 nguyên liệu, tồn kho 15 thứ khác."""
    moi = sorted({m for x in mon for m in x})
    de = []
    for _ in range(n * 200):
        if len(de) == n:
            break
        cong_thuc = rng.choice(mon)
        thieu = rng.choice(cong_thuc)
        if phan(thieu) != phan_nao or thieu not in bang:
            continue
        dung = set(bang[thieu]) - set(cong_thuc)
        if not dung:
            continue
        la = [m for m in moi if m not in cong_thuc and m not in dung]
        kho = rng.sample(la, 15)
        if co_dap_an:
            kho[0] = rng.choice(sorted(dung))
            rng.shuffle(kho)
        de.append((thieu, cong_thuc, kho, dung))
    return de


def main():
    rng = random.Random(42)
    td, bang, mon = tu_dien(), doc_bang(), doc_mon()
    ma = sorted(td)
    nhom = {m: td[m]["category"] for m in ma}
    cau = [rng.sample(x, len(x)) for x in mon["train"] for _ in range(3)]
    w = Word2Vec(cau, vector_size=100, window=20, min_count=1, sg=1, negative=10, sample=1e-3, epochs=20,
                 seed=42, workers=1)
    tb = w.wv.vectors.mean(0)
    v1 = dai_1(np.stack([w.wv[m] if m in w.wv else tb for m in ma]))
    v2 = dai_1(np.stack([w.syn1neg[w.wv.key_to_index[m]] if m in w.wv else tb for m in ma]))

    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("google/embeddinggemma-2")
    v3 = dai_1(np.asarray(st.encode([f"{td[m]['nameEn']} ({td[m]['nameVi']})" for m in ma], batch_size=32,
                                    convert_to_numpy=True, show_progress_bar=False), dtype="float32"))
    v3 = dai_1(v3 - v3.mean(0))  # bỏ phần chung của mọi tên để các tên khác nhau tách xa hơn
    RA.mkdir(parents=True, exist_ok=True)
    np.savez(RA / "vectors.npz", ids=np.array(ma), w2v=v1, context=v2, meaning=v3)

    # Học trọng số: mỗi món tập train tạo vài câu hỏi "thiếu X, ứng viên Y có thay được không"
    tinh = dac_trung(ma, v1, v2, v3, nhom)
    X, y = [], []
    for thieu, ct, kho, dung in de_thi(mon["train"], bang, "train", 3000, rng):
        X.append(tinh(thieu, kho, ct))
        y += [m in dung for m in kho]
    X = np.concatenate(X)
    tbx, dlx = X.mean(0), X.std(0) + 1e-6
    lr = LogisticRegression(max_iter=1000).fit((X - tbx) / dlx, y)
    hc = {"features": ["word2vec", "meaning", "same_category", "fits_dish"], "mean": tbx.tolist(),
          "std": dlx.tolist(), "coef": lr.coef_[0].tolist(), "bias": float(lr.intercept_[0]), "min_score": 0.0}
    print("trọng số", dict(zip(hc["features"], np.round(lr.coef_[0], 2))))
    (RA / "ranker.json").write_text(json.dumps(hc, indent=1), encoding="utf-8")
    s = Substituter(RA)

    def do(co, khong, dung_bang=False):
        t1 = t3 = im = 0
        for thieu, ct, kho, dung in co:
            k = [r["ingredient_id"] for r in s.rank(thieu, kho, ct, dung_bang=dung_bang)]
            t1 += bool(k) and k[0] in dung
            t3 += any(m in dung for m in k)
        for thieu, ct, kho, _ in khong:
            im += not s.rank(thieu, kho, ct, dung_bang=dung_bang)
        return {"top1": round(t1 / len(co), 3), "top3": round(t3 / len(co), 3), "silent_when_none": round(im / len(khong), 3)}

    # Ngưỡng: cân giữa tìm ra món thay và im lặng khi không có gì hợp
    v_co, v_kh = de_thi(mon["val"], bang, "val", 300, rng), de_thi(mon["val"], bang, "val", 300, rng, False)
    tot = (-1, 0)
    for ng in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        s.nguong = ng
        r = do(v_co, v_kh)
        tot = max(tot, (r["top1"] + 2 * r["silent_when_none"], ng))  # gợi ý sai tệ hơn im lặng
    hc["min_score"] = tot[1]
    (RA / "ranker.json").write_text(json.dumps(hc, indent=1), encoding="utf-8")

    t_co, t_kh = de_thi(mon["test"], bang, "test", 500, rng), de_thi(mon["test"], bang, "test", 500, rng, False)
    kq = {"questions": len(t_co), "min_score": tot[1]}
    goc = s.hs.copy()
    s.nguong = 0
    for ten, giu in (("word2vec_only", [1, 0, 0, 0]), ("embeddinggemma2_only", [0, 1, 0, 0]),
                     ("same_category_only", [0, 0, 1, 0])):
        s.hs = np.array(giu, float)
        kq[ten] = do(t_co, t_kh)
    s.hs = goc
    kq["combined_no_threshold"] = do(t_co, t_kh)
    s.nguong = tot[1]
    kq["combined"] = do(t_co, t_kh)
    kq["with_table"] = do(t_co, t_kh, True)
    kq["invented"] = sum(r["ingredient_id"] not in kho for t, c, kho, _ in t_co + t_kh for r in s.rank(t, kho, c))
    vd = []
    for thieu, ct, kho, dung in t_co[:12]:
        r = s.rank(thieu, kho, ct, dung_bang=False)
        vd.append([td[thieu]["nameVi"], [td[x["ingredient_id"]]["nameVi"] for x in r],
                   [td[m]["nameVi"] for m in kho if m in dung]])
    kq["examples"] = vd
    for k, v in kq.items():
        print(k, v)
    (DANH_GIA / "results").mkdir(exist_ok=True)
    (DANH_GIA / "results" / "substitution.json").write_text(
        json.dumps(kq, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
