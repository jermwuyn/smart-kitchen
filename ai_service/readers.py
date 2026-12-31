"""Các bản đọc ảnh cho T14, T15, T35. Bản nào cũng cùng đầu vào và đầu ra nên thay nhau được.

Vào: ảnh PIL và việc ("receipt" hoặc "photo").
Ra : [{"name", "ingredient_id" (chỉ ảnh nguyên liệu), "quantity", "unit", "counted", "p"}]
"""
import json
import math

from .gemini_client import hoi_gemini
from .ingredients import tu_dien

_SO = {"type": "number"}
_CHU = {"type": "string"}


def _khuon(mon, bat_buoc):
    return {"type": "object", "required": ["items"], "properties": {
        "items": {"type": "array", "items": {"type": "object", "properties": mon, "required": bat_buoc}}}}


class GeminiReader:
    def __init__(self, cau_hinh):
        self.kw = {"model": cau_hinh["gemini_model"], "cho": cau_hinh["gemini_timeout_seconds"]}

    def __call__(self, anh, viec):
        return self._hoa_don(anh) if viec == "receipt" else self._nguyen_lieu(anh)

    def _hoa_don(self, anh):
        de = ("Đây là hóa đơn siêu thị Việt Nam. Liệt kê các dòng thực phẩm đã mua, tên chép đúng như in. "
              "Bỏ qua hàng không phải thực phẩm (túi, nước giặt, đồ dùng), giảm giá, thuế VAT và tổng tiền. "
              "quantity là số đã mua, unit là đơn vị in trên hóa đơn (kg, gói, hộp...) hoặc chuỗi rỗng. "
              "confidence từ 0 đến 1. Không có thực phẩm thì trả danh sách rỗng.")
        kq = hoi_gemini(de, _khuon({"name": _CHU, "quantity": _SO, "unit": _CHU, "confidence": _SO},
                                   ["name", "quantity", "unit", "confidence"]), anh, **self.kw)
        return [{"name": m["name"], "quantity": float(m["quantity"]), "unit": (m["unit"] or "").lower() or None,
                 "p": min(max(float(m["confidence"]), 0), 1)} for m in kq["items"] if m["name"].strip()]

    def _nguyen_lieu(self, anh):
        td = tu_dien()
        ds = "\n".join(f"{k} | {d['nameVi']} | {d['nameEn']}" for k, d in td.items())
        de = ("Liệt kê nguyên liệu nấu ăn nhìn thấy rõ trong ảnh, mỗi loại một dòng, count là số cái/củ/quả/gói đếm được. "
              "id lấy từ danh sách dưới đây, không có mã phù hợp thì để chuỗi rỗng. Không đoán thứ bị che, "
              f"bỏ qua món đã nấu. confidence từ 0 đến 1.\n{ds}")
        kq = hoi_gemini(de, _khuon({"id": _CHU, "name": _CHU, "count": _SO, "confidence": _SO},
                                   ["id", "name", "count", "confidence"]), anh, **self.kw)
        ra, da_co = [], set()
        for m in kq["items"]:
            ma = m["id"] if m["id"] in td else None  # mã bịa ra thì bỏ
            if ma in da_co:
                continue
            if ma:
                da_co.add(ma)
            ra.append({"name": m["name"], "ingredient_id": ma, "quantity": float(m["count"]) or 1.0, "counted": True,
                       "p": min(max(float(m["confidence"]), 0), 1)})
        return ra


class LocalReader:
    """Qwen3.5-2B chạy trên máy: có LoRA là bản tự train, không có là bản gốc (T35)."""

    def __init__(self, vision_model, thu_muc_models, nhin_lai=None):
        self.vm = vision_model
        self.nhin_lai = nhin_lai  # {"min_items", "confirm"} hoặc None để tắt
        self.hc = {}
        for viec in ("receipt", "photo"):
            f = thu_muc_models / f"{viec}_lora" / "calibration.json"
            if viec in vision_model.adapters and f.exists():
                self.hc[viec] = json.loads(f.read_text(encoding="utf-8"))

    def __call__(self, anh, viec, goc=False):
        mon = self.vm.doc_anh([anh], viec, goc=goc)[0]
        hc = None if goc else self.hc.get(viec)
        for m in mon:
            m["p"] = hieu_chinh(m["p"], hc)
        # Cảnh nhiều món: model đã học hay bỏ sót, nên nhìn lại bằng model gốc. Món tìm thêm luôn cần người xem lại.
        da_co = {m["ingredient_id"] for m in mon if m.get("ingredient_id")} if viec == "photo" else ()
        if not goc and self.nhin_lai and viec in self.vm.adapters and len(da_co) >= self.nhin_lai["min_items"]:
            for m in self.vm.nhin_lai(anh, da_co):
                if m["yes"] >= self.nhin_lai["confirm"]:
                    mon.append({**m, "p": min(0.7, m["yes"] * 0.7)})
        return mon


def hieu_chinh(p, hc):
    """Đổi xác suất thô của model thành xác suất đúng thật, đo trên tập val."""
    p = min(max(0.5 if p is None else p, 1e-4), 1 - 1e-4)
    if not hc:
        return p
    return 1 / (1 + math.exp(-(hc["a"] * math.log(p / (1 - p)) + hc["b"])))
