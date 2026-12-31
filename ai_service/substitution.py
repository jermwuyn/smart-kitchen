"""T17: xếp hạng nguyên liệu thay thế, CHỈ trong những thứ đang có trong bếp.

Điểm mỗi ứng viên = bảng thay thế soạn tay (data/ingredients/substitutions.csv, có sẵn tỷ lệ và ghi chú vị)
trước, rồi tới model: Word2Vec (học từ 4.146 món), EmbeddingGemma 2 (nghĩa của tên), cùng nhóm hay không.
Ứng viên lấy từ danh sách tồn kho nên không thể bịa ra nguyên liệu ngoài bếp.
Không có gì đủ hợp thì trả danh sách rỗng, không gợi ý đại.
"""
import csv
import json
from pathlib import Path

import numpy as np

from .ingredients import tu_dien

GOC = Path(__file__).resolve().parent.parent
BANG = GOC / "data" / "ingredients" / "substitutions.csv"


# Những nhóm mà mỗi thứ có công dụng riêng (bột nở, muối nở, nước mắm...): giống tên không có nghĩa là thay được,
# nên chỉ tin bảng soạn tay, không cho model đoán.
CHI_TIN_BANG = {"Làm bánh", "Gia vị, nước chấm", "Gạo, bột, bún mì", "Trứng, sữa"}


def doc_bang():
    """{mã thiếu: {mã thay: (tỷ lệ, ghi chú vị, thứ tự)}}"""
    bang = {}
    with open(BANG, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            d = bang.setdefault(r["missing_id"], {})
            d[r["substitute_id"]] = (r["ratio_note"], r["flavor_note"], len(d))
    return bang


def dac_trung(ma, w2v, ngu_canh, nghia, nhom):
    """Hàm (thiếu, ứng viên, các mã khác trong món) -> ma trận số đo. Mọi vector đã dài 1."""
    vt = {m: i for i, m in enumerate(ma)}

    def tinh(thieu, ung_vien, mon=()):
        t, u = vt[thieu], np.array([vt[c] for c in ung_vien])
        khac = [vt[m] for m in mon if m in vt and m != thieu]
        hop = (w2v[u] @ ngu_canh[khac].T).mean(1) if khac else np.zeros(len(u))
        return np.stack([w2v[u] @ w2v[t], nghia[u] @ nghia[t],
                         np.array([nhom[ma[i]] == nhom[thieu] for i in u], float), hop], 1)
    return tinh


class Substituter:
    def __init__(self, thu_muc):
        d = np.load(Path(thu_muc) / "vectors.npz", allow_pickle=False)
        hc = json.loads((Path(thu_muc) / "ranker.json").read_text(encoding="utf-8"))
        self.ma = [str(m) for m in d["ids"]]
        nhom = {m["canonicalKey"]: m["category"] for m in tu_dien().values()}
        self.nhom = nhom
        self.tinh = dac_trung(self.ma, d["w2v"], d["context"], d["meaning"], nhom)
        self.tb, self.dl, self.hs = (np.array(hc[k]) for k in ("mean", "std", "coef"))
        self.lech, self.nguong = hc["bias"], hc["min_score"]
        self.bang = doc_bang()
        self.co = set(self.ma)

    def diem_model(self, thieu, ung_vien, mon=()):
        z = (self.tinh(thieu, ung_vien, mon) - self.tb) / self.dl @ self.hs + self.lech
        return 1 / (1 + np.exp(-z))

    def rank(self, thieu, ton_kho, mon=(), k=3, dung_bang=True):
        """Trả [{ingredient_id, score, ratio_note, flavor_note, source}], tốt nhất đứng đầu."""
        ung_vien = [m for m in dict.fromkeys(ton_kho) if m != thieu and m not in set(mon) and m in self.co]
        if thieu not in self.co or not ung_vien:
            return []
        bang = self.bang.get(thieu, {}) if dung_bang else {}
        kq = []
        for m, p in zip(ung_vien, self.diem_model(thieu, ung_vien, mon)):
            if m in bang:
                ty_le, vi, thu_tu = bang[m]
                kq.append((2 - thu_tu * 0.1, m, max(0.75, 0.95 - 0.05 * thu_tu), ty_le, vi, "table"))
            elif p >= self.nguong and not (dung_bang and (
                    self.nhom[thieu] in CHI_TIN_BANG or self.nhom[m] != self.nhom[thieu])):
                kq.append((p, m, p, None, None, "model"))
        kq.sort(key=lambda x: -x[0])
        return [{"ingredient_id": m, "score": round(float(s), 3), "ratio_note": t, "flavor_note": v, "source": n}
                for _, m, s, t, v, n in kq[:k]]


class TableSubstituter:
    """Bản tạm (T33a): chỉ tra bảng soạn tay, không cần model."""

    def __init__(self):
        self.bang = doc_bang()

    def rank(self, thieu, ton_kho, mon=(), k=3):
        d, ngoai = self.bang.get(thieu, {}), set(mon)
        co = sorted((d[m][2], m) for m in set(ton_kho) if m in d and m not in ngoai)
        return [{"ingredient_id": m, "score": round(max(0.75, 0.95 - 0.05 * t), 3), "ratio_note": d[m][0],
                 "flavor_note": d[m][1], "source": "table"} for t, m in co[:k]]


class GeminiSubstituter:
    """Hỏi Gemini, nhưng chỉ nhận mã đang có trong kho."""

    def __init__(self, cau_hinh):
        self.kw = {"model": cau_hinh["gemini_model"], "cho": cau_hinh["gemini_timeout_seconds"]}

    def rank(self, thieu, ton_kho, mon=(), k=3):
        from .gemini_client import hoi_gemini

        td = tu_dien()
        kho = [m for m in dict.fromkeys(ton_kho) if m in td and m != thieu and m not in set(mon)]
        if not kho or thieu not in td:
            return []
        chu, so = {"type": "string"}, {"type": "number"}
        khuon = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "items": {
            "type": "object", "required": ["id", "ratioNote", "flavorNote", "confidence"],
            "properties": {"id": {"type": "string", "enum": kho}, "ratioNote": chu, "flavorNote": chu,
                           "confidence": so}}}}}
        de = (f"Món ăn Việt Nam cần {td[thieu]['nameVi']} nhưng đang thiếu. Các nguyên liệu khác trong món: "
              f"{', '.join(td[m]['nameVi'] for m in mon if m in td)}. Trong bếp CHỈ có:\n"
              + "\n".join(f"{m} | {td[m]['nameVi']}" for m in kho)
              + f"\nChọn tối đa {k} thứ thay được, tốt nhất trước. Không có gì hợp thì trả danh sách rỗng, đừng chọn "
                "đại. ratioNote: cách đổi lượng. flavorNote: vị món đổi ra sao. Mỗi câu ngắn, tiếng Việt.")
        ra = []
        for m in hoi_gemini(de, khuon, **self.kw)["items"]:
            if m["id"] in kho and m["id"] not in {r["ingredient_id"] for r in ra}:  # chặn mã ngoài kho
                ra.append({"ingredient_id": m["id"], "score": round(min(max(float(m["confidence"]), 0), 1), 3),
                           "ratio_note": m["ratioNote"], "flavor_note": m["flavorNote"], "source": "gemini"})
        return ra[:k]
