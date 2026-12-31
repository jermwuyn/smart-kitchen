"""So thời gian đọc hóa đơn khi LoRA để rời và khi đã gộp vào model, trên các hóa đơn nhiều dòng nhất."""
import json
import sys
import time
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(GOC), str(Path(__file__).resolve().parent)]
from evaluate_vision import ANH, OUTPUT, doc  # noqa: E402
from PIL import Image  # noqa: E402

from ai_service.vision_model import VisionModel  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    phia = {r["id"]: r["split"] for r in doc(GOC / "data/evaluation/split_receipts.csv")}
    r = [x for x in map(json.loads, open(OUTPUT / "receipt_labels.jsonl", encoding="utf-8")) if phia[x["id"]] == "test"]
    r = sorted(r, key=lambda x: -len(x["items"]))[:8]
    anh = [Image.open(ANH / "receipts" / f"{x['id']}.jpg") for x in r]
    m = VisionModel({"receipt": GOC / "models" / "receipt_lora"})
    gop, kq = m.gop, {}
    for ten in ("roi", "gop"):
        m.gop = gop if ten == "gop" else (lambda viec: m.model.set_adapter(viec) if viec else None)
        m.doc_anh(anh[:1], "receipt")
        giay, ra = [], []
        for a in anh:
            t = time.perf_counter()
            ra.append([(x["name"], x["quantity"]) for x in m.doc_anh([a], "receipt")[0]])
            giay.append(round(time.perf_counter() - t, 2))
        kq[ten] = ra
        print(ten, "giây từng ảnh", giay, "tổng", round(sum(giay), 1), "số món", [len(x) for x in ra], flush=True)
    print("hóa đơn đọc giống hệt nhau:", sum(a == b for a, b in zip(kq["roi"], kq["gop"])), "/", len(anh))


if __name__ == "__main__":
    main()
