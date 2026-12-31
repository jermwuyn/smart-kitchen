"""Chốt chặn sau model hóa đơn: bỏ hàng không phải đồ ăn, túi, thuế và dòng tổng tiền (FR-08).

Model đã học bỏ các dòng này nhưng thỉnh thoảng vẫn lấy nhầm bột giặt, kem đánh răng.
Bỏ nhầm đồ ăn tệ hơn để sót một dòng thừa (người dùng không thấy món đã mất), nên chỉ dùng cụm từ
rõ nghĩa và nhãn hiệu riêng; các chữ có nhiều nghĩa như "két", "treo", "clear" không được dùng một mình.
"""
import re
import unicodedata
from functools import lru_cache

from rapidfuzz import fuzz

from .ingredients import bo_dau, tu_dien

HANG = re.compile(
    r"\b(nuoc (giat|giet|xa (vai|quan)|lau (san|kinh|bep)|rua (chen|bat|tay|mat|rau)|tay (toilet|bon|javel)|hoa (nam|nu|hong))|"
    r"bot (giat|giet)|vien giat|dau (goi|xa)|goi dau|sua (tam|rua mat|duong the)|srm|xa (bong|phong)|kem (danh|dung) (rang|da)|"
    r"nuoc suc mieng|ban chai|cham soc da|lan khu mui|sap thom|xit phong|khan (giay|uot|tam|mat)|giay (ve sinh|an cao cap|lau)|"
    r"tui (rac|nilon|nylon|ni long|xop|dung rac|tu huy|sinh hoc|dung hang)|bang ve sinh|bim (ta|quan|bobby|huggies|merries|molfix)|"
    r"ta (quan|dan)|bat lua|thuoc la|khau trang|gang tay|num (vu|ti|pigeon)|binh sua|mang boc|coc giay|"
    r"dao cao|pin (aa|aaa|con tho|panasonic|energizer)|vo viet|but bi)\b")
NHAN_HIEU = ("lifebuoy", "colgate", "ariel", "comfort", "downy", "sunlight", "sunsilk", "closeup", "pigeon", "pantene",
             "rejoice", "whisper", "huggies", "kotex", "vmhome", "enchanteur", "palmolive")
TIEN = re.compile(r"\b(vat|gtgt|tong (tien|cong|so)|thue|giam gia|khuyen mai|chiet khau|tien (mat|thua|tra)|thanh toan|"
                  r"nhan vien|ma so|hoa don|the thanh vien|diem tich)\b")


@lru_cache(maxsize=1)
def _ten_trong_tu_dien():
    return {bo_dau(n) for d in tu_dien().values() for n in [d["nameVi"], *d["synonyms"]]}


def khong_phai_do_an(ten):
    t = " ".join(re.sub(r"[^a-z0-9 ]", " ", bo_dau(ten)).split())
    if t in _ten_trong_tu_dien():  # "mì vắt" không phải dòng VAT
        return False
    # Bỏ dấu thì "đậu gói", "dâu gói", "gói đậu" giống hệt "dầu gội", "gội đầu", nên phải thấy đúng dấu mới bỏ
    co_dau = unicodedata.normalize("NFC", ten).lower()
    if "dầu gội" not in co_dau and "gội đầu" not in co_dau:
        t = re.sub(r"\b(dau goi|goi dau)\b", " ", t)
    if HANG.search(t):
        return True
    # "VAT10 SUA TUOI" là một món có in thuế suất ở đầu dòng, nên chỉ bỏ khi phần còn lại không có tên hàng
    if TIEN.search(t) and len(re.sub(r"\d+", " ", TIEN.sub(" ", t)).split()) < 2:
        return True
    return any(fuzz.ratio(w, n) >= 86 for w in t.split() if len(w) >= 5 for n in NHAN_HIEU)
