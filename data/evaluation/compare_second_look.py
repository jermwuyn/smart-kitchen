"""T24: làm bước nhìn lại nhanh hơn để ảnh nhiều món dưới 6 giây. CHỈ dùng tập val.

Đo thời gian trọn một ảnh (đọc lần đầu + nhìn lại) và số món tìm được của từng cách.
"""
import sys
import time
from pathlib import Path

from PIL import Image

DAY = Path(__file__).resolve().parent
GOC = DAY.parent.parent
sys.path[:0] = [str(GOC), str(DAY)]
from evaluate_vision import OUTPUT, doc, file_anh  # noqa: E402

from ai_service.ingredients import ma_tu_ten_anh  # noqa: E402
from ai_service.vision_model import VisionModel  # noqa: E402

CACH = {"đang dùng (tên + số, 110 chữ)": dict(toi_da=110, diem_xac_nhan=460_000, chi_ten=False),
        "chỉ tên, 60 chữ, ảnh đủ nét": dict(toi_da=60, diem_xac_nhan=460_000),
        "chỉ tên, 60 chữ, xác nhận ảnh nhỏ": dict(toi_da=60, diem_xac_nhan=230_000),
        "chỉ tên, 40 chữ, xác nhận ảnh nhỏ": dict(toi_da=40, diem_xac_nhan=230_000)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    phia = {r["image"]: r["split"] for r in doc(DAY / "split_photos.csv")}
    mau = []
    for r in doc(OUTPUT / "photo_labels.csv"):
        if phia.get(r["image"]) == "val" and r["image"].startswith("lvis/"):
            bu = set(r["added_ids"].split())
            mau.append((Image.open(file_anh(r["image"])).convert("RGB"),
                        {ma_tu_ten_anh(x.split("|")[0]) for x in r["items"].split(";")} - bu, bu))
    m = VisionModel({"photo": GOC / "models" / "photo_lora"})
    for ten, kw in CACH.items():
        co = can = ngoai = 0
        giay = []
        for anh, dung, bu in mau:
            m.gop("photo")
            t = time.perf_counter()
            g = {x["ingredient_id"] for x in m.doc_anh([anh], "photo")[0]} - {None}
            if len(g) >= 2:
                g |= {x["ingredient_id"] for x in m.nhin_lai(anh, g, **kw) if x["yes"] >= 0.7}
                m.gop("photo")  # tính luôn thời gian trả model về trạng thái sẵn sàng
                giay.append(time.perf_counter() - t)
            can, co, ngoai = can + len(dung), co + len(g & dung), ngoai + len(g - dung - bu)
        giay.sort()
        print(f"{ten:36} thấy {co}/{can} = {co / can:.3f}, ngoài nhãn {ngoai} | {len(giay)} ảnh nhìn lại: "
              f"giữa {giay[len(giay) // 2]:.1f}s, p95 {giay[int(len(giay) * .95)]:.1f}s, lâu nhất {giay[-1]:.1f}s, "
              f"quá 6s {sum(x > 6 for x in giay)}", flush=True)


if __name__ == "__main__":
    main()
