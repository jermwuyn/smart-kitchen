"""Đổi số lượng đọc được về đơn vị dùng trong kho: 'SUA TUOI 180ML' x 4 -> 720 ml, '0.512 kg' -> 512 g."""
import re

from .ingredients import tu_dien

GOI = r"(\d+(?:[.,]\d+)?)\s*(kgs?|grs?|gam|gram|g|ml|lít|lit|l)(?![a-zà-ỹ])"
VE_GOC = {"kg": ("g", 1000), "g": ("g", 1), "gam": ("g", 1), "gram": ("g", 1), "gr": ("g", 1), "ml": ("ml", 1),
          "l": ("ml", 1000), "lit": ("ml", 1000), "lít": ("ml", 1000)}
DEM = r"(\d{1,3})\s*(?:quả|qua|trái|trai|trứng|trung|t|q|c|cây|cay|gói|goi|hộp|hop|h|chai|lon|ly)(?![a-zà-ỹ\d])"


def _goc(dv):
    return VE_GOC.get(dv) or VE_GOC.get(dv.rstrip("s"))


def co_goi(ten):
    """Khối lượng một gói in trong tên: ('g' hoặc 'ml', số) hoặc None. Hiểu '4x180ml' và '180ml*4'."""
    t = ten.lower()
    m = None
    for m in re.finditer(GOI, t):
        pass  # lấy lần ghi cuối, thường là khối lượng tịnh
    if not m:
        return None
    dv, so = _goc(m.group(2)), float(m.group(1).replace(",", "."))
    truoc, sau = re.search(r"(\d{1,2})\s*[x*]\s*$", t[:m.start()]), re.match(r"\s*[x*]\s*(\d{1,2})(?!\d)", t[m.end():])
    nhan = truoc or sau
    return dv[0], so * dv[1] * (int(nhan.group(1)) if nhan else 1)


def quy_doi(ma, ten, so, don_vi, tu_hoa_don=True):
    """Trả (số lượng, đơn vị, có chắc không) theo đơn vị mặc định của nguyên liệu nếu đổi được."""
    so = so if so and so > 0 else 1.0
    dv = (don_vi or "").lower().strip()
    if tu_hoa_don and not dv and so != int(so) and so < 30:
        dv = "kg"  # siêu thị chỉ ghi số lẻ khi cân ký
    d = tu_dien().get(ma)
    dich = d["defaultUnit"] if d else None
    doi = {c["fromUnit"]: (c["toUnit"], c["factor"]) for c in d["unitConversions"]} if d else {}
    cai = next(((u, s) for u, (_, s) in doi.items() if u not in ("kg", "lít")), None)
    if _goc(dv):
        goc, he = _goc(dv)
        tong = (goc, so * he)
    else:
        goi = co_goi(ten) if tu_hoa_don else None
        tong = (goi[0], goi[1] * so) if goi else None
    if tong is None:
        dem = re.search(DEM, ten.lower()) if tu_hoa_don else None
        if dem and int(dem.group(1)) > 0:
            so = so * int(dem.group(1))
        if dich in ("g", "ml"):
            if cai:
                return _tron(so * cai[1]), dich, False
            return _tron(so), dv or "gói", False
        return _tron(so), dich or dv or "cái", True
    if dich in ("g", "ml"):
        return _tron(tong[1]), (dich if tong[0] != dich and dich == "ml" else tong[0]), True
    if dich in ("hộp", "gói", "cây", "ổ"):
        dem = re.search(DEM, ten.lower())
        if not _goc(dv):
            return _tron(so * (int(dem.group(1)) if dem else 1)), dich, True
    return _tron(tong[1]), tong[0], True  # hàng cân ký thì giữ đúng số gam, không đoán ra số quả


def _tron(x):
    return float(round(x, 1)) if x < 10 else float(round(x))
