"""T24: đo cả hệ thống như khi người dùng dùng thật, từ ảnh tới JSON cuối cùng.

  python data/evaluation/run_benchmark.py trained      # các model tự train
  python data/evaluation/run_benchmark.py temporary    # bản tạm chạy trên máy: Qwen gốc + rapidfuzz + bảng
  python data/evaluation/run_benchmark.py gemini       # cần GEMINI_API_KEY, tốn khoảng 290 lượt gọi

Ảnh được nén như ứng dụng (rộng tối đa 1024, JPEG 75) rồi đi qua AiService.scan().
Mục tiêu của T24: hóa đơn >= 80% dòng đúng, bỏ hết túi/thuế, ảnh >= 75%, mỗi ảnh < 6 giây, 0 món bịa.
Kết quả: data/evaluation/results/benchmark_<bản>.json
"""
import argparse
import io
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

DAY = Path(__file__).resolve().parent
GOC = DAY.parent.parent
sys.path.insert(0, str(GOC))
sys.path.insert(0, str(DAY))
from evaluate_vision import ANH, OUTPUT, doc, file_anh  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402

from ai_service.config import doc_cau_hinh  # noqa: E402
from ai_service.ingredients import bo_dau, tu_dien  # noqa: E402
from ai_service.pipeline import AiError, AiService  # noqa: E402
from ai_service.quantity import quy_doi  # noqa: E402
from ai_service.substitution import doc_bang  # noqa: E402

BAN = {"trained": {"receipt": ["trained"], "photo": ["trained"], "name": ["trained"], "substitution": ["trained"]},
       "temporary": {"receipt": ["base"], "photo": ["base"], "name": ["rapidfuzz"], "substitution": ["table"]},
       "gemini": {"receipt": ["gemini"], "photo": ["gemini"], "name": ["trained", "rapidfuzz"],
                  "substitution": ["gemini"]}}
RAC = re.compile(r"\b(vat|tong|thue|giam gia|khuyen mai|tui (nilon|nylon|xop|sinh hoc|dung)|tien|thanh toan|"
                 r"nhan vien|ma so|hoa don|the thanh vien|diem)\b")


def nhu_ung_dung(duong_dan):
    a = ImageOps.exif_transpose(Image.open(duong_dan)).convert("RGB")
    if a.width > 1024:
        a = a.resize((1024, round(a.height * 1024 / a.width)), Image.LANCZOS)
    ra = io.BytesIO()
    a.save(ra, "JPEG", quality=75)
    return ra.getvalue()


def quet(ai, duong_dan, mode, giay):
    t = time.perf_counter()
    try:
        r = ai.scan(nhu_ung_dung(duong_dan), mode)["data"]["draftItems"]
    except AiError as e:
        return None, e.ma
    giay.append(time.perf_counter() - t)
    return r, None


def tl(a, b):
    return round(a / b, 4) if b else None


def do_hoa_don(ai, n):
    phia = {r["id"]: r["split"] for r in doc(DAY / "split_receipts.csv")}
    mau = [r for r in map(json.loads, open(OUTPUT / "receipt_labels.jsonl", encoding="utf-8"))
           if phia[r["id"]] == "test"][:n or None]
    giay, c, chi_tiet = [], dict.fromkeys("dong ten so ma dung du rac phi_lay phi trong trong_ok loi tu tu_dung".split(), 0), []
    for r in mau:
        kq, loi = quet(ai, ANH / "receipts" / f"{r['id']}.jpg", "RECEIPT", giay)
        c["loi"] += loi is not None
        con, that = list(kq or []), [x for x in r["items"] if x["type"] == "food"]
        dung_dong = set()
        for x in that:
            c["dong"] += 1
            diem = [(fuzz.ratio(bo_dau(x["name"]), bo_dau(d["rawName"])), -i) for i, d in enumerate(con)]
            if not diem or max(diem)[0] < 80:
                continue
            d = con.pop(-max(diem)[1])
            ma = d["canonicalIngredientId"] == x["ingredient_id"]
            muon = quy_doi(x["ingredient_id"], x["name"], x["quantity"], x["unit"])[:2]
            so = ma and d["unit"] == muon[1] and abs(d["quantity"] - muon[0]) <= 0.02 * muon[0]
            c["ten"] += 1
            c["ma"] += ma
            c["so"] += so or (not ma and d["quantity"] == quy_doi(d["canonicalIngredientId"], x["name"], x["quantity"], x["unit"])[0])
            c["dung"] += so
            dung_dong.add(d["tempId"]) if so else None
        c["du"] += len(con)
        phi = [bo_dau(x["name"]) for x in r["items"] if x["type"] != "food"]
        c["phi"] += len(phi)
        for d in kq or []:
            t = bo_dau(d["rawName"])
            c["phi_lay"] += any(fuzz.ratio(t, p) >= 80 for p in phi)
            c["rac"] += bool(RAC.search(t))
            if not d["needsReview"]:
                c["tu"] += 1
                c["tu_dung"] += d["tempId"] in dung_dong
        if not that:
            c["trong"] += 1
            c["trong_ok"] += not kq
        chi_tiet.append({"id": r["id"], "error": loi, "truth": that, "result": [
            [d["rawName"], d["canonicalIngredientId"], d["quantity"], d["unit"], d["confidenceScore"], d["needsReview"]]
            for d in kq or []]})
    giay.sort()
    return {"receipts": len(mau), "food_lines": c["dong"], "name_read": tl(c["ten"], c["dong"]),
            "id_correct": tl(c["ma"], c["dong"]), "line_fully_correct": tl(c["dung"], c["dong"]),
            "name_and_quantity_correct": tl(c["so"], c["dong"]), "extra_lines": c["du"],
            "non_food_lines": c["phi"], "non_food_taken": c["phi_lay"], "vat_bag_total_taken": c["rac"],
            "no_food_receipts": c["trong"], "no_food_correct": c["trong_ok"], "rejected_images": c["loi"],
            "auto_accepted": c["tu"], "auto_accepted_correct": tl(c["tu_dung"], c["tu"]),
            "seconds_median": tl(giay[len(giay) // 2], 1), "seconds_p95": tl(giay[int(len(giay) * .95)], 1),
            "seconds_max": tl(giay[-1], 1)}, chi_tiet


def do_anh(ai, n):
    mau, giay, chi_tiet = doc(DAY / "photo_answers.csv")[:n or None], [], []
    c = {k: dict.fromkeys("can co sai la tu tu_dung".split(), 0) for k in ("real_scene", "single_item")}
    loi = 0
    for r in mau:
        kq, e = quet(ai, file_anh(r["image"]), "INGREDIENTS", giay)
        loi += e is not None
        can, duoc = set(r["required_ids"].split()), set(r["optional_ids"].split())
        doan = {d["canonicalIngredientId"]: d for d in kq or []}
        x = c["real_scene" if r["image"].startswith("lvis/") else "single_item"]
        x["la"] += sum(d["canonicalIngredientId"] is None for d in kq or [])
        doan.pop(None, None)
        x["can"] += len(can)
        x["co"] += len(can & set(doan))
        x["sai"] += len(set(doan) - can - duoc)
        tu = {m for m, d in doan.items() if not d["needsReview"]}
        x["tu"] += len(tu - (duoc - can))
        x["tu_dung"] += len(tu & can)
        chi_tiet.append({"image": r["image"], "error": e, "need": sorted(can), "ok": sorted(duoc), "result": [
            [d["rawName"], d["canonicalIngredientId"], d["quantity"], d["confidenceScore"]] for d in kq or []]})
    c["all"] = {k: sum(x[k] for x in c.values()) for k in c["real_scene"]}
    giay.sort()
    return {"photos": len(mau), "rejected_images": loi, **{k: {
        "items": x["can"], "recall": tl(x["co"], x["can"]), "precision": tl(x["co"], x["co"] + x["sai"]),
        "wrong_items": x["sai"], "unknown_names": x["la"], "auto_accepted": x["tu"],
        "auto_accepted_correct": tl(x["tu_dung"], x["tu"])} for k, x in c.items()},
        "seconds_median": tl(giay[len(giay) // 2], 1), "seconds_p95": tl(giay[int(len(giay) * .95)], 1),
        "seconds_max": tl(giay[-1], 1)}, chi_tiet


def do_ten(ai):
    mau = doc(DAY / "ingredient_names.csv")
    kq = ai.ten[0][1].match([r["raw_name"] for r in mau])
    sai = [[r["raw_name"], r["ingredient_id"], k["ingredient_id"], k["confidence"]] for r, k in zip(mau, kq)
           if (k["ingredient_id"] or "") != r["ingredient_id"]]
    chac = [(r, k) for r, k in zip(mau, kq) if k["ingredient_id"] and k["confidence"] >= 0.75]
    return {"names": len(mau), "correct": tl(len(mau) - len(sai), len(mau)), "auto_accepted": len(chac),
            "auto_accepted_correct": tl(sum(r["ingredient_id"] == k["ingredient_id"] for r, k in chac), len(chac))}, sai


def do_thay_the(ai):
    """20 kho giả lập dựng từ món thật trong tập giữ riêng, thêm 300 kho nữa để tìm món bịa."""
    rng, td, bang = random.Random(2027), tu_dien(), doc_bang()
    phia = {r["dish_id"]: r["split"] for r in doc(DAY / "split_recipes.csv")}
    mon = [r for r in doc(OUTPUT / "recipe_ingredients.csv") if phia[r["dish_id"]] == "test"]
    dem = Counter(m for r in mon for m in r["ingredient_ids"].split())

    def kho_khac(ct):  # bếp thật hay có gia vị và đồ phổ biến, nên món càng hay gặp càng dễ có trong kho
        con = [m for m in sorted(dem) if m not in ct]
        return list(dict.fromkeys(rng.choices(con, [dem[m] ** 0.7 for m in con], k=15)))

    bia = co = hop = xem = 0
    vd, giay = [], []
    for i in range(320):
        r = rng.choice(mon)
        ct = r["ingredient_ids"].split()
        thieu = rng.choice([m for m in ct if m in bang] or ct)
        kho = [m for m in ct if m != thieu] + kho_khac(ct)
        t = time.perf_counter()
        kq = ai.substitute({"recipeId": r["dish_id"], "recipeTitle": r["dish_name"], "ingredientIds": ct,
                            "missing": [{"canonicalIngredientId": thieu, "requiredQuantity": 100, "unit": "g"}],
                            "inventory": [{"canonicalIngredientId": m, "quantity": 1, "unit": "g"} for m in kho]})
        giay.append(time.perf_counter() - t)
        s = kq["data"]["substitutions"]
        bia += sum(x["substituteWith"]["canonicalIngredientId"] not in kho for x in s)
        co_san = [m for m in bang.get(thieu, {}) if m in kho and m not in ct]
        if co_san:
            xem += 1
            hop += bool(s) and s[0]["substituteWith"]["canonicalIngredientId"] in co_san
        co += bool(s)
        if i < 20:
            vd.append({"dish": r["dish_name"], "missing": td[thieu]["nameVi"], "stock": [td[m]["nameVi"] for m in kho],
                       "suggested": s[0]["substituteWith"]["nameVi"] if s else None,
                       "ratio": s[0]["ratioNote"] if s else None, "flavor": s[0]["flavorNote"] if s else None})
        if i == 19 and ai.thay[0][0] == "gemini":
            break
    giay.sort()
    return {"scenarios": len(giay), "invented": bia, "with_suggestion": co, "known_answer_in_stock": xem,
            "known_answer_chosen": hop, "seconds_max": round(giay[-1], 3)}, vd


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("ban", choices=BAN)
    p.add_argument("--limit", type=int, default=0, help="chỉ đo vài ảnh đầu, để thử")
    p.add_argument("--only", choices=["receipt", "photo", "text"])
    a = p.parse_args()
    ch = doc_cau_hinh()
    ch.update(BAN[a.ban])
    if a.only == "text":
        ch.update(receipt=[], photo=[])
    ai = AiService(ch)
    kq, ct = {"backends": ai.health()}, {}
    for ten, ham in (("receipt", lambda: do_hoa_don(ai, a.limit)), ("photo", lambda: do_anh(ai, a.limit)),
                     ("name", lambda: do_ten(ai)), ("substitution", lambda: do_thay_the(ai))):
        if a.only and ten != a.only and not (a.only == "text" and ten in ("name", "substitution")):
            continue
        kq[ten], ct[ten] = ham()
        print(ten, json.dumps(kq[ten], ensure_ascii=False, indent=1), flush=True)
    if not a.limit:
        ra = DAY / "results"
        ra.mkdir(exist_ok=True)
        f = ra / f"benchmark_{a.ban}{'_' + a.only if a.only else ''}.json"
        f.write_text(json.dumps({"summary": kq, "details": ct}, ensure_ascii=False, indent=1), encoding="utf-8",
                     newline="\n")


if __name__ == "__main__":
    main()
