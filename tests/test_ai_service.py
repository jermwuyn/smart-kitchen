"""Kiểm tra phần ghép nối, không cần GPU, không cần mạng.  Chạy:  python -m pytest tests -q"""
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ai_service import api, gemini_client, pipeline  # noqa: E402
from ai_service.config import doc_cau_hinh  # noqa: E402
from ai_service.ingredients import tu_dien  # noqa: E402
from ai_service.non_food import khong_phai_do_an  # noqa: E402
from ai_service.quantity import quy_doi  # noqa: E402

TAM = {"receipt": ["gemini"], "photo": ["gemini"], "name": ["rapidfuzz"], "substitution": ["table"]}


def anh_jpg(sang=128, net=True):
    rng = np.random.default_rng(0)
    a = np.full((300, 300, 3), sang, "uint8") if not net else rng.integers(0, 2 * sang, (300, 300, 3), "uint8")
    ra = io.BytesIO()
    Image.fromarray(a).save(ra, "JPEG")
    return ra.getvalue()


@pytest.fixture
def gemini(monkeypatch):
    """Máy chủ giả của Gemini: trả lời đúng khuôn thật của API."""
    hop = {"items": [], "ma": 200, "yeu_cau": None}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            hop["yeu_cau"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            than = json.dumps({"candidates": [{"content": {"parts": [{"text": json.dumps({"items": hop["items"]})}]}}]})
            self.send_response(hop["ma"])
            self.end_headers()
            self.wfile.write(than.encode())

        def log_message(self, *_):
            pass

    may = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=may.serve_forever, daemon=True).start()
    monkeypatch.setattr(gemini_client, "DIA_CHI", f"http://127.0.0.1:{may.server_port}")
    monkeypatch.setenv("GEMINI_API_KEY", "khoa-gia-de-test")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    yield hop
    may.shutdown()


@pytest.fixture
def client(gemini, monkeypatch):
    for viec, ban in TAM.items():
        monkeypatch.setenv("AI_" + viec.upper(), ",".join(ban))
    with TestClient(api.app) as c:
        yield c


def quet(client, mode="RECEIPT", anh=None, **form):
    return client.post("/api/v1/ai/scan-inventory", data={"mode": mode, **form},
                       files={"image": ("a.jpg", anh or anh_jpg(), "image/jpeg")})


def test_hoa_don_dung_mau_srs(client, gemini):
    gemini["items"] = [{"name": "BA ROI HEO C.P 500G", "quantity": 1, "unit": "", "confidence": 0.97},
                       {"name": "RAU MUONG NUOC", "quantity": 1, "unit": "kg", "confidence": 0.9}]
    kho = [{"id": "inv_1", "canonicalIngredientId": "ing_thit_ba_chi", "quantity": 300, "unit": "g"}]
    r = quet(client, inventory=json.dumps(kho), remainingQuota=4).json()
    assert r["success"] and r["data"]["mode"] == "RECEIPT" and r["data"]["remainingQuota"] == 4
    a, b = r["data"]["draftItems"]
    assert set(a) == {"tempId", "rawName", "canonicalIngredientId", "displayName", "quantity", "unit",
                      "confidenceScore", "needsReview", "suggestedLocation", "suggestedExpiryDate", "duplicateWarning"}
    assert (a["canonicalIngredientId"], a["quantity"], a["unit"]) == ("ing_thit_ba_chi", 500, "g")
    assert a["duplicateWarning"] == {"isDuplicate": True, "existingItemId": "inv_1", "existingQuantity": 300,
                                     "existingUnit": "g"}
    assert (b["canonicalIngredientId"], b["quantity"], b["unit"]) == ("ing_rau_muong", 1000, "g")
    assert b["duplicateWarning"]["isDuplicate"] is False


def test_anh_nguyen_lieu_bo_ma_bia(client, gemini):
    gemini["items"] = [{"id": "ing_ca_chua", "name": "cà chua", "count": 3, "confidence": 0.9},
                       {"id": "ing_khong_co_that", "name": "vật lạ", "count": 1, "confidence": 0.9}]
    a, b = quet(client, "INGREDIENTS").json()["data"]["draftItems"]
    assert (a["canonicalIngredientId"], a["quantity"], a["unit"], a["needsReview"]) == ("ing_ca_chua", 3, "quả", False)
    assert b["canonicalIngredientId"] is None and b["needsReview"]


@pytest.mark.parametrize("anh,ma", [(anh_jpg(8), "IMAGE_UNCLEAR"), (anh_jpg(net=False), "IMAGE_UNCLEAR"),
                                    (b"khong phai anh", "IMAGE_INVALID")])
def test_anh_xau(client, anh, ma):
    r = quet(client, anh=anh)
    assert r.status_code in (400, 422) and r.json()["error"]["code"] == ma and r.json()["success"] is False


def test_ai_loi_thi_bao_nhe_nhang(client, gemini):
    gemini["ma"] = 500
    r = quet(client)
    assert r.status_code == 503 and r.json()["error"]["code"] == "AI_UNAVAILABLE"


def test_mode_sai(client):
    assert quet(client, "ABC").json()["error"]["code"] == "INVALID_REQUEST"


def yeu_cau(kho, thieu="ing_nuoc_dua_tuoi"):
    return {"recipeId": "r1", "recipeTitle": "Thịt kho", "ingredientIds": ["ing_thit_ba_chi", thieu],
            "missing": [{"canonicalIngredientId": thieu, "requiredQuantity": 500, "unit": "ml"}],
            "inventory": [{"canonicalIngredientId": k, "quantity": 1, "unit": "g"} for k in kho]}


def test_thay_the(client):
    r = client.post("/api/v1/ai/substitute", json=yeu_cau(["ing_duong_thot_not", "ing_muoi"])).json()
    s = r["data"]["substitutions"][0]
    assert s["substituteWith"]["canonicalIngredientId"] == "ing_duong_thot_not"
    assert s["ratioNote"] and s["flavorNote"] and s["missingIngredient"]["requiredQuantity"] == 500
    assert client.post("/api/v1/ai/substitute", json=yeu_cau(["ing_muoi"])).json()["data"]["substitutions"] == []


def test_gemini_khong_duoc_them_mon_ngoai_kho(gemini):
    from ai_service.substitution import GeminiSubstituter

    gemini["items"] = [{"id": "ing_vang_ngoai_kho", "ratioNote": "x", "flavorNote": "y", "confidence": 1},
                       {"id": "ing_duong", "ratioNote": "x", "flavorNote": "y", "confidence": 0.8}]
    kq = GeminiSubstituter(doc_cau_hinh()).rank("ing_nuoc_dua_tuoi", ["ing_duong"], [])
    assert [k["ingredient_id"] for k in kq] == ["ing_duong"]


def test_tu_dung_ban_ke_khi_thieu_model(tmp_path, gemini):
    ch = doc_cau_hinh()
    ch.update(models_dir=tmp_path, receipt=["trained", "gemini"], photo=["gemini"], name=["trained", "rapidfuzz"],
              substitution=["trained", "table"])
    assert pipeline.AiService(ch).health() == {"receipt": ["gemini"], "photo": ["gemini"], "name": ["rapidfuzz"],
                                               "substitution": ["table"]}


@pytest.mark.parametrize("vao,ra", [
    (("ing_thit_ba_chi", "BA ROI HEO C.P 500G", 1, None), (500, "g")),
    (("ing_sua_tuoi", "SUA TUOI TH 4x180ML", 1, None), (720, "ml")),
    (("ing_trung_ga", "TRUNG GA HOP 10 QUA", 2, None), (20, "quả")),
    (("ing_ca_chua", "CA CHUA", 0.512, None), (512, "g")),
    (("ing_mi_goi", "MI HAO HAO 75G", 5, "gói"), (5, "gói")),
])
def test_quy_doi(vao, ra):
    assert quy_doi(*vao)[:2] == ra


def test_tu_dien_du_truong():
    assert len(tu_dien()) == 262
    for d in tu_dien().values():
        assert d["defaultLocation"] in ("FRIDGE", "FREEZER", "PANTRY") and d["defaultShelfLifeDays"] > 0


@pytest.mark.parametrize("ten", [
    "Két bia Tiger 24 lon", "Bia Heineken két", "Thịt trâu treo gác bếp", "Cá khô khan", "Chén chè", "Trà Clear",
    "Kẹo Gift", "Bánh Thai Trang", "VAT10 SUA TUOI TH 180ML", "Bim bim khoai tây", "Nước hoa quả ép", "Giấy gói sa tế",
    "Pinwheel cam", "Bánh tráng", "Nước rau má", "Mì Ý Barilla", "Sữa tươi Vinamilk", "Kem dừa", "Thuế 8% thịt bò úc",
    "Sữa tiệt trùng Vinamilk hương dâu gói 220ml", "SUA HUONG DAU GOI 220ML",
    "Đậu gói 500g", "DAU GOI 200G", "Gói đậu xanh 300g", "Mì vắt", "Gà nướng giấy bạc"])
def test_loc_khong_bo_nham_do_an(ten):
    assert not khong_phai_do_an(ten)


@pytest.mark.parametrize("ten", ["Bột giặt OMO 720g", "NRT LIFEBOUY 450G", "Bàn chải Cogate", "VAT 10%", "Tổng tiền",
                                 "Túi nilon", "Dầu gội Clear 650g", "Nước rửa chén Sunlight"])
def test_loc_hang_khong_phai_do_an(ten):
    assert khong_phai_do_an(ten)


def test_nhin_lai_chi_khi_nhieu_mon_va_luon_can_xem_lai(tmp_path):
    from ai_service.readers import LocalReader

    class GiaLap:
        adapters = {"photo": "x"}
        so = 2

        def doc_anh(self, ds, viec, goc=False):
            return [[{"name": m, "ingredient_id": m, "quantity": 1, "p": 0.99} for m in ("ing_ca_chua", "ing_ca_rot")[:self.so]]]

        def nhin_lai(self, anh, da_co):
            return [{"name": "egg", "ingredient_id": "ing_trung_ga", "quantity": 1, "p": 0.9, "yes": 0.99},
                    {"name": "x", "ingredient_id": "ing_tom", "quantity": 1, "p": 0.9, "yes": 0.4}]

    vm = GiaLap()
    doc = LocalReader(vm, tmp_path, {"min_items": 2, "confirm": 0.7})
    kq = doc(None, "photo")
    assert [m["ingredient_id"] for m in kq] == ["ing_ca_chua", "ing_ca_rot", "ing_trung_ga"] and kq[-1]["p"] < 0.75
    vm.so = 1
    assert len(doc(None, "photo")) == 1
