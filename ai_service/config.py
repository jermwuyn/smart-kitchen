"""Cấu hình: việc nào dùng bản nào. Đổi trong config.json, không phải sửa code (T33c).

Mỗi việc có một danh sách bản theo thứ tự ưu tiên; bản đầu không chạy được thì tự dùng bản kế.
  trained   : model Kora tự train          gemini : gọi Gemini (cần biến môi trường GEMINI_API_KEY)
  base      : Qwen gốc chưa train           rapidfuzz, table : cách tạm, không cần model
Có thể ghi đè tạm bằng biến môi trường, ví dụ  AI_RECEIPT=gemini,base
"""
import json
import os
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
HOP_LE = {"receipt": {"trained", "gemini", "base"}, "photo": {"trained", "gemini", "base"},
          "name": {"trained", "rapidfuzz"}, "substitution": {"trained", "gemini", "table"}}


def doc_cau_hinh(duong_dan=None):
    ch = json.loads(Path(duong_dan or Path(__file__).with_name("config.json")).read_text(encoding="utf-8"))
    for viec, hop_le in HOP_LE.items():
        if os.getenv("AI_" + viec.upper()):
            ch[viec] = os.environ["AI_" + viec.upper()].replace(" ", "").split(",")
        if isinstance(ch[viec], str):
            ch[viec] = [ch[viec]]
        la = set(ch[viec]) - hop_le
        if la or not ch[viec]:
            raise ValueError(f"config '{viec}': giá trị lạ {sorted(la)}, chỉ nhận {sorted(hop_le)}")
    ch["models_dir"] = GOC / ch["models_dir"]
    ch["gemini_model"] = os.getenv("GEMINI_MODEL", ch["gemini_model"])
    return ch
