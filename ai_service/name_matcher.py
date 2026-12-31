"""T16: đổi tên nguyên liệu bất kỳ thành mã chuẩn, kèm độ tin cậy đã hiệu chỉnh.

Cách làm: e5-small biến tên thành vector, tìm các tên đã biết gần nhất (tra theo nghĩa),
cộng thêm điểm giống chữ của rapidfuzz (bắt lỗi chính tả). Độ tin cậy là xác suất đúng,
học từ tập val, nên ngưỡng needsReview 0,75 của SRS dùng được đúng nghĩa.
Tên không phải nguyên liệu trong danh sách (dầu gội, bia, kẹo...) trả về mã None.
"""
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz, process

from .ingredients import bo_dau, chuan_hoa_ten, tu_dien

DAI_NHAT = 32


def _co_dau(t):
    """Chữ thường còn dấu, bỏ khối lượng và ký hiệu."""
    t = re.sub(r"\b\d+([.,]\d+)?\s*(kg|g|gr|ml|l|lít)?\b", " ", unicodedata.normalize("NFC", t).lower())
    return " ".join(re.sub(r"[^\w ]|\b(kg|gói|hộp|chai|túi|khay)\b", " ", t).split())


@lru_cache(1)
def _bang_tu_dien():
    co_dau, khong_dau = {}, {}
    for ma, d in tu_dien().items():
        for t in [d["nameVi"], *d["synonyms"]]:
            co_dau[_co_dau(t)] = ma
            khong_dau.setdefault(bo_dau(_co_dau(t)), set()).add(ma)
    return co_dau, khong_dau


def tra_dung_tu_dien(ten):
    """Mã của tên có sẵn trong từ điển, hoặc None. Tên gõ không dấu mà ứng với hai mã thì không trả."""
    co_dau, khong_dau = _bang_tu_dien()
    k = _co_dau(ten)
    if k in co_dau:
        return co_dau[k]
    if k == bo_dau(k):  # chỉ khi người dùng gõ không dấu
        ma = khong_dau.get(k, set())
        if len(ma) == 1:
            return next(iter(ma))
    return None


class MaHoa:
    """Biến tên thành vector dài 1. Hai tên cùng nguyên liệu thì tích vô hướng gần 1."""

    def __init__(self, thu_muc, thiet_bi=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.may = thiet_bi or "cpu"  # model nhỏ, CPU vẫn chỉ vài mili giây, để dành GPU cho model ảnh
        self.tok = AutoTokenizer.from_pretrained(str(thu_muc))
        self.model = AutoModel.from_pretrained(str(thu_muc), use_kernels=False).to(self.may).eval()

    def tinh(self, ten):
        torch = self.torch
        v = self.tok(["query: " + chuan_hoa_ten(t) for t in ten], padding=True, truncation=True,
                     max_length=DAI_NHAT, return_tensors="pt").to(self.may)
        h = self.model(**v).last_hidden_state
        che = v["attention_mask"][..., None].to(h.dtype)
        return torch.nn.functional.normalize((h * che).sum(1) / che.sum(1), dim=-1)

    def __call__(self, ten, lo=256):
        with self.torch.inference_mode():
            return np.concatenate([self.tinh(ten[i:i + lo]).float().cpu().numpy() for i in range(0, len(ten), lo)])


class NameMatcher:
    def __init__(self, thu_muc, thiet_bi=None):
        thu_muc = Path(thu_muc)
        self.ma_hoa = MaHoa(thu_muc, thiet_bi)
        d = json.loads((thu_muc / "index.json").read_text(encoding="utf-8"))
        self.dat_danh_sach(d["names"], d["ids"])
        self.hc = json.loads((thu_muc / "calibration.json").read_text(encoding="utf-8"))

    def dat_danh_sach(self, ten, ma):
        """Danh sách tên đã biết. Mã rỗng "" nghĩa là "không phải nguyên liệu trong danh sách"."""
        self.khoa = [chuan_hoa_ten(t) for t in ten]
        self.cac_ma = sorted(set(ma))
        vt = {m: i for i, m in enumerate(self.cac_ma)}
        self.cot = np.array([vt[m] for m in ma])
        self.vec = self.ma_hoa(ten)
        self.khong = vt.get("", -1)

    def _diem(self, ten):
        """Điểm cao nhất của từng mã: (n tên, n mã) cho nghĩa và cho chữ."""
        khoa = [chuan_hoa_ten(t) for t in ten]
        cos = self.ma_hoa(ten) @ self.vec.T
        chu = process.cdist(khoa, self.khoa, scorer=fuzz.token_sort_ratio, workers=-1) / 100
        gop_cos = np.full((len(ten), len(self.cac_ma)), -1.0)
        gop_chu = np.zeros_like(gop_cos)
        for j in range(len(self.cac_ma)):
            cot = self.cot == j
            gop_cos[:, j] = cos[:, cot].max(1)
            gop_chu[:, j] = chu[:, cot].max(1)
        return gop_cos, gop_chu

    def dac_trung(self, ten, w):
        """Mã tốt nhất và các số đo để đoán xem nó có đúng không."""
        cos, chu = self._diem(ten)
        diem = cos + w * chu
        k = diem.copy()
        if self.khong >= 0:
            k[:, self.khong] = -9
        nhat = k.argmax(1)
        i = np.arange(len(ten))
        nhi = k.copy()
        nhi[i, nhat] = -9
        x = np.stack([cos[i, nhat], chu[i, nhat], diem[i, nhat] - nhi.max(1),
                      diem[i, nhat] - (diem[:, self.khong] if self.khong >= 0 else 0)], 1)
        return [self.cac_ma[j] for j in nhat], x

    def match(self, ten):
        """Danh sách tên -> [{"ingredient_id": mã hoặc None, "confidence": 0..1}]"""
        if not ten:
            return []
        ma, x = self.dac_trung(ten, self.hc["w"])
        z = (x - np.array(self.hc["mean"])) / np.array(self.hc["std"]) @ np.array(self.hc["coef"]) + self.hc["bias"]
        p = 1 / (1 + np.exp(-z))
        kq = [{"ingredient_id": m if q >= self.hc["min_accept"] else None,
               "confidence": round(float(q if q >= self.hc["min_accept"] else 1 - q), 3)} for m, q in zip(ma, p)]
        # Tên trùng hẳn với từ điển thì không cần đoán. So CÓ DẤU trước, vì "rau ngổ" và "rau ngò" bỏ dấu là như nhau.
        for i, t in enumerate(ten):
            m = tra_dung_tu_dien(t)
            if m:
                kq[i] = {"ingredient_id": m, "confidence": 0.99}
        return kq


class RapidfuzzMatcher:
    """Bản tạm (T33a): so chữ với từ điển, không cần model. Cùng đầu vào, đầu ra với NameMatcher."""

    def __init__(self):
        self.ten, self.ma = [], []
        for k, d in tu_dien().items():
            for t in [d["nameVi"], *d["synonyms"]]:
                self.ten.append(chuan_hoa_ten(t))
                self.ma.append(k)

    def match(self, ten):
        kq = []
        for t in ten:
            k = chuan_hoa_ten(t)
            # tên dài nhất nằm trọn trong dòng hóa đơn thắng: "nuoc mam" thắng "nuoc"
            nhat = max(range(len(self.ten)), key=lambda i: (
                round(fuzz.token_set_ratio(k, self.ten[i])), fuzz.token_sort_ratio(k, self.ten[i])))
            bo, sx = fuzz.token_set_ratio(k, self.ten[nhat]), fuzz.token_sort_ratio(k, self.ten[nhat])
            tin = (0.6 * bo + 0.4 * sx) / 100
            kq.append({"ingredient_id": self.ma[nhat] if tin >= 0.6 else None,
                       "confidence": round(tin if tin >= 0.6 else 1 - tin, 3)})
        return kq
