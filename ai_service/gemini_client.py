"""Gọi Gemini qua REST, luôn nhận JSON đúng khuôn. Chìa khóa chỉ đọc từ biến môi trường GEMINI_API_KEY."""
import base64
import io
import json
import os
import urllib.error
import urllib.request

DIA_CHI = "https://generativelanguage.googleapis.com/v1beta"


class GeminiError(RuntimeError):
    pass


def co_khoa():
    return bool(os.getenv("GEMINI_API_KEY"))


def hoi_gemini(de_bai, khuon, anh=None, model="gemini-3.5-flash-lite", cho=20):
    """de_bai: chữ; khuon: JSON Schema; anh: ảnh PIL (không bắt buộc). Trả về dict."""
    if not co_khoa():
        raise GeminiError("chưa đặt GEMINI_API_KEY")
    phan = []
    if anh is not None:
        ra = io.BytesIO()
        anh.convert("RGB").save(ra, "JPEG", quality=85)
        phan.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(ra.getvalue()).decode()}})
    phan.append({"text": de_bai})
    than = {"contents": [{"role": "user", "parts": phan}],
            "generationConfig": {"responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": khuon}}}}
    yeu_cau = urllib.request.Request(
        f"{DIA_CHI}/models/{model}:generateContent", json.dumps(than).encode(),
        {"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    try:
        with urllib.request.urlopen(yeu_cau, timeout=cho) as r:
            kq = json.load(r)
        return json.loads("".join(p.get("text", "") for p in kq["candidates"][0]["content"]["parts"]
                                  if not p.get("thought")))
    except urllib.error.HTTPError as e:  # chỉ giữ mã lỗi, không ghi khóa hay nội dung
        raise GeminiError(f"Gemini trả lỗi HTTP {e.code}") from None
    except (OSError, KeyError, IndexError, ValueError) as e:
        raise GeminiError(f"Gemini không dùng được: {type(e).__name__}") from None
