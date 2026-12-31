"""Ghép mọi phần thành hai chức năng của ứng dụng, trả JSON đúng mẫu SRS mục 5.2.

  AiService.scan(ảnh, mode)      -> POST /api/v1/ai/scan-inventory
  AiService.substitute(yêu cầu)  -> POST /api/v1/ai/substitute

Đổi giữa bản tạm và bản tự train chỉ bằng config.json; đầu vào, đầu ra không đổi (T33c).
Ảnh chỉ nằm trong RAM, không ghi ra đĩa. Service không tự lưu gì vào kho.
"""
import io
import logging
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageOps

from .config import doc_cau_hinh
from .gemini_client import co_khoa
from .ingredients import tu_dien
from .non_food import khong_phai_do_an
from .quantity import quy_doi

log = logging.getLogger("ai_service")
VIEC = {"RECEIPT": "receipt", "INGREDIENTS": "photo"}


class AiError(Exception):
    """Lỗi có mã để ứng dụng hiện đúng câu cho người dùng."""

    def __init__(self, ma, thong_bao, http=422):
        super().__init__(thong_bao)
        self.ma, self.thong_bao, self.http = ma, thong_bao, http


def mo_anh(du_lieu):
    try:
        anh = Image.open(io.BytesIO(du_lieu))
        if anh.width * anh.height > 50_000_000:
            raise ValueError
        return ImageOps.exif_transpose(anh).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise AiError("IMAGE_INVALID", "Không đọc được ảnh. Hãy dùng ảnh JPG hoặc PNG.", 400) from None


def do_ro(anh):
    """(độ sáng 0..255, độ nét). Độ nét là phương sai của biên cạnh trên ảnh thu về 512 điểm."""
    x = anh.convert("L")
    x.thumbnail((512, 512))
    a = np.asarray(x, "float32")
    canh = a[1:-1, 1:-1] * 4 - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return float(a.mean()), float(canh.var())


def kiem_tra_ro(anh):
    if min(anh.size) < 64:
        raise AiError("IMAGE_UNCLEAR", "Ảnh quá nhỏ. Hãy chụp lại gần hơn hoặc nhập bằng tay.")
    sang, net = do_ro(anh)
    if sang < 25:
        raise AiError("IMAGE_UNCLEAR", "Ảnh quá tối. Hãy chụp lại nơi sáng hơn hoặc nhập bằng tay.")
    if net < 12:
        raise AiError("IMAGE_UNCLEAR", "Ảnh bị mờ. Hãy giữ chắc máy và chụp lại, hoặc nhập bằng tay.")


class AiService:
    def __init__(self, cau_hinh=None):
        self.ch = cau_hinh or doc_cau_hinh()
        self.khoa = threading.Lock()  # một card đồ họa thì mỗi lúc chỉ đọc một ảnh
        self.td = tu_dien()
        self._vm = None
        self.doc = {v: self._chon(v) for v in ("receipt", "photo")}
        self.ten = self._chon("name")
        self.thay = self._chon("substitution")

    # ---- chọn bản theo cấu hình ----
    def _chon(self, viec):
        ra = []
        for ban in self.ch[viec]:
            try:
                ra.append((ban, self._tao(viec, ban)))
            except Exception as e:  # thiếu file model, thiếu khóa, thiếu thư viện...
                log.warning("%s: bỏ qua bản '%s' (%s: %s)", viec, ban, type(e).__name__, e)
        if not ra:
            log.error("%s: không có bản nào chạy được", viec)
        return ra

    def _tao(self, viec, ban):
        goc = self.ch["models_dir"]
        if ban == "gemini":
            if not co_khoa():
                raise RuntimeError("chưa đặt GEMINI_API_KEY")
            if viec == "substitution":
                from .substitution import GeminiSubstituter
                return GeminiSubstituter(self.ch)
            from .readers import GeminiReader
            return GeminiReader(self.ch)
        if viec in ("receipt", "photo"):
            return self._qwen(viec, ban)
        if viec == "name":
            from .name_matcher import NameMatcher, RapidfuzzMatcher
            return NameMatcher(goc / "name_matcher") if ban == "trained" else RapidfuzzMatcher()
        from .substitution import Substituter, TableSubstituter
        return Substituter(goc / "substitution") if ban == "trained" else TableSubstituter()

    def _qwen(self, viec, ban):
        from .readers import LocalReader
        from .vision_model import VisionModel

        lora = {v: self.ch["models_dir"] / f"{v}_lora" for v in ("receipt", "photo")}
        if ban == "trained" and not (lora[viec] / "adapter_config.json").exists():
            raise FileNotFoundError(lora[viec])
        if self._vm is None:
            dung = {v: d for v, d in lora.items() if "trained" in self.ch[v] and (d / "adapter_config.json").exists()}
            self._vm = LocalReader(VisionModel(dung), self.ch["models_dir"], self.ch.get("second_look"))
        if ban == "base":
            return lambda anh, v, r=self._vm: r(anh, v, goc=True)
        return self._vm

    def _chay(self, cac_ban, ham):
        """Chạy bản đầu, lỗi thì sang bản kế. Trả (tên bản, kết quả)."""
        for ten, ban in cac_ban:
            try:
                return ten, ham(ban)
            except Exception as e:
                log.warning("bản '%s' lỗi: %s: %s", ten, type(e).__name__, e)
        raise AiError("AI_UNAVAILABLE", "AI đang bận. Hãy thử lại hoặc nhập bằng tay.", 503)

    # ---- quét ảnh ----
    def scan(self, du_lieu, mode, inventory=(), remaining_quota=None):
        t0 = time.perf_counter()
        if mode not in VIEC:
            raise AiError("INVALID_MODE", "mode phải là RECEIPT hoặc INGREDIENTS.", 400)
        viec = VIEC[mode]
        anh = mo_anh(du_lieu)
        kiem_tra_ro(anh)
        with self.khoa:
            ban, mon = self._chay(self.doc[viec], lambda doc: doc(anh, viec))
        mon = [m for m in mon if m["p"] >= self.ch["drop_below"][viec]]
        if viec == "receipt":
            mon = [m for m in mon if not khong_phai_do_an(m["name"])]
            _, ghep = self._chay(self.ten, lambda t: t.match([m["name"] for m in mon])) if mon else ("", [])
            for m, g in zip(mon, ghep):
                m["ingredient_id"] = g["ingredient_id"]
                m["p"] = m["p"] * g["confidence"] if g["ingredient_id"] else min(m["p"], 0.5)
        kho = {}
        for x in inventory:
            kho.setdefault(x.get("canonicalIngredientId"), x)
        nhap = [self._dong(i, m, viec, kho) for i, m in enumerate(mon, 1)]
        log.info("scan %s: %s, %d món, %.1f giây", mode, ban, len(nhap), time.perf_counter() - t0)
        return {"success": True, "data": {"scanId": "scan_" + str(uuid.uuid4()).replace("-", "_"), "mode": mode,
                                          "remainingQuota": remaining_quota, "draftItems": nhap}}

    def _dong(self, i, m, viec, kho):
        ma = m.get("ingredient_id")
        d = self.td.get(ma)
        so, dv, chac = quy_doi(ma, m["name"], m["quantity"], m.get("unit"), viec == "receipt")
        tin = round(float(min(max(m["p"], 0), 1)), 2)
        han = None
        if d:
            ngay = datetime.now(timezone.utc) + timedelta(days=d["defaultShelfLifeDays"])
            han = ngay.strftime("%Y-%m-%dT00:00:00.000Z")
        cu = kho.get(ma) if ma else None
        return {"tempId": f"tmp_{i:02d}", "rawName": m["name"], "canonicalIngredientId": ma,
                "displayName": d["nameVi"] if d else m["name"], "quantity": so, "unit": dv, "confidenceScore": tin,
                # số lượng phải ước lượng trên hóa đơn thì cũng nhờ người dùng xem lại
                "needsReview": d is None or tin < self.ch["review_below"] or (viec == "receipt" and not chac),
                "suggestedLocation": d["defaultLocation"] if d else "FRIDGE", "suggestedExpiryDate": han,
                "duplicateWarning": {"isDuplicate": cu is not None,
                                     "existingItemId": cu.get("id") if cu else None,
                                     "existingQuantity": cu.get("quantity", 0) if cu else 0,
                                     "existingUnit": cu.get("unit") if cu else None}}

    # ---- thay thế nguyên liệu ----
    def substitute(self, yc):
        """yc: {recipeId, recipeTitle, ingredientIds, missing: [{canonicalIngredientId, requiredQuantity, unit}],
        inventory: [{canonicalIngredientId, quantity, unit}]}"""
        kho = {x["canonicalIngredientId"]: x for x in yc["inventory"] if (x.get("quantity") or 0) > 0}
        thieu_het = {m["canonicalIngredientId"] for m in yc["missing"]}
        mon = [m for m in yc.get("ingredientIds") or [] if m not in thieu_het]
        ra, da_dung = [], set()
        for m in yc["missing"]:
            ma = m["canonicalIngredientId"]
            if ma not in self.td:
                continue
            con = [x for x in kho if x not in thieu_het and x not in da_dung]
            _, xep = self._chay(self.thay, lambda t: t.rank(ma, con, mon))
            xep = [x for x in xep if x["ingredient_id"] in kho]  # chốt chặn cuối: không bao giờ có món ngoài kho
            if not xep:
                continue
            x = xep[0]
            da_dung.add(x["ingredient_id"])
            s, k = self.td[x["ingredient_id"]], kho[x["ingredient_id"]]
            ra.append({
                "missingIngredient": {"canonicalIngredientId": ma, "nameVi": self.td[ma]["nameVi"],
                                      "requiredQuantity": m.get("requiredQuantity"), "unit": m.get("unit")},
                "substituteWith": {"canonicalIngredientId": x["ingredient_id"], "nameVi": s["nameVi"],
                                   "availableQuantityInKitchen": k["quantity"], "unit": k.get("unit")},
                "ratioNote": x["ratio_note"] or f"Bắt đầu với cùng lượng {s['nameVi'].lower()}, nếm rồi thêm dần.",
                "flavorNote": x["flavor_note"] or (f"Vị sẽ thiên về {s['nameVi'].lower()} thay vì "
                                                   f"{self.td[ma]['nameVi'].lower()}. Nên thử một phần nhỏ trước.")})
        return {"success": True, "data": {"recipeId": yc.get("recipeId"), "recipeTitle": yc.get("recipeTitle"),
                                          "fromCache": False, "substitutions": ra}}

    def health(self):
        return {"receipt": [b for b, _ in self.doc["receipt"]], "photo": [b for b, _ in self.doc["photo"]],
                "name": [b for b, _ in self.ten], "substitution": [b for b, _ in self.thay]}
