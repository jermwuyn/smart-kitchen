"""T14, T15: dạy thêm cho Qwen3.5-2B bằng LoRA (chỉ học một lớp mỏng ~1% tham số).

  python data/training/train_vision_lora.py receipt    # T14, đọc hóa đơn
  python data/training/train_vision_lora.py photo      # T15, ảnh nguyên liệu
  thêm --steps 20 để chạy thử vài phút trước khi chạy thật

Vừa với card 8 GB: ảnh giới hạn số điểm, chỉ tính điểm số cho phần câu trả lời,
gradient checkpointing, mỗi lượt 1 ảnh và cộng dồn 8 ảnh mới cập nhật một lần.
Sau mỗi vòng đo sai số trên tập val, giữ bản tốt nhất. Đứt giữa chừng thì thêm --resume.
Kết quả: models/<việc>_lora/ (không đưa lên git) và data/training/output/<việc>_training_log.csv
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageEnhance

THU_MUC = Path(__file__).resolve().parent
GOC = THU_MUC.parent.parent
sys.path.insert(0, str(GOC))
from ai_service.vision_model import VisionModel, thu_nho, tin_nhan, viet_dap_an  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUTPUT = THU_MUC / "output"
DANH_GIA = GOC / "data" / "evaluation"
# Ảnh Kaggle chỉ có một món. Dạy toàn ảnh như vậy thì model quen kể đúng một món rồi dừng, nên mỗi vòng:
# mỗi mã 20 ảnh để nguyên, 25 ảnh khác đem ghép 3-6 ảnh thành một ảnh nhiều món, và ảnh LVIS (cảnh thật) dạy 2 lần.
DE_NGUYEN, DE_GHEP, LAN_LVIS = 20, 25, 2


def doc(file):
    with open(file, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def nap_du_lieu(viec):
    """{'train': [(đường dẫn ảnh, đáp án, mã nhóm)], 'val': [...]}"""
    ra = defaultdict(list)
    if viec == "receipt":
        phia = {r["id"]: r["split"] for r in doc(DANH_GIA / "split_receipts.csv")}
        for x in open(OUTPUT / "receipt_labels.jsonl", encoding="utf-8"):
            r = json.loads(x)
            mon = [(m["name"], m["quantity"], m["unit"]) for m in r["items"] if m["type"] == "food"]
            ra[phia[r["id"]]].append((THU_MUC / "images" / "receipts" / f"{r['id']}.jpg",
                                      viet_dap_an(viec, mon), "receipt"))
    else:
        phia = {r["image"]: r["split"] for r in doc(DANH_GIA / "split_photos.csv")}
        for r in doc(OUTPUT / "photo_labels.csv"):
            nguon, ten = r["image"].split("/", 1)
            if nguon == "lvis":
                duong = THU_MUC / "images" / "lvis" / f"{ten}.jpg"
            else:
                duong = THU_MUC / "images" / "kaggle" / f"{ten}.jpg"
            mon = [m.split("|") for m in r["items"].split(";") if m]
            nhom = "lvis" if nguon == "lvis" else mon[0][0]
            ra[phia.get(r["image"], "train")].append((duong, viet_dap_an(viec, mon), nhom))
    return ra


def mot_vong(ds, rng):
    """Chọn ảnh cho một vòng dạy. Phần tử đầu là đường dẫn, hoặc danh sách đường dẫn nếu là ảnh ghép."""
    theo = defaultdict(list)
    for d in ds:
        theo[d[2]].append(d)
    ra, ghep = [], []
    for nhom, v in theo.items():
        if nhom == "receipt":
            ra += v
        elif nhom == "lvis":
            ra += v * LAN_LVIS
        else:
            v = rng.sample(v, min(len(v), DE_NGUYEN + DE_GHEP))
            ra += v[:DE_NGUYEN]
            ghep += v[DE_NGUYEN:]
    rng.shuffle(ghep)
    while ghep:
        n = rng.randint(3, 6)
        nhom, ghep = ghep[:n], ghep[n:]
        dem = {}
        for _, dap_an, _ in nhom:
            for dong in dap_an.splitlines():
                ten, so = dong.split(" | ")
                cu = dem.get(ten, "0")
                dem[ten] = "?" if "?" in (so, cu) else f"{float(cu) + float(so):g}"  # "?" = không đếm được
        ra.append(([d[0] for d in nhom], viet_dap_an("photo", list(dem.items())), "ghep"))
    rng.shuffle(ra)
    return ra


def mo_anh(duong, rng):
    """Mở một ảnh, hoặc ghép nhiều ảnh thành lưới."""
    if not isinstance(duong, list):
        return Image.open(duong)
    n = len(duong)
    cot = 2 if n <= 4 else 3
    if rng.random() < 0.3:
        cot = n if n == 3 else 2
    hang = math.ceil(n / cot)
    o = 340
    nen = Image.new("RGB", (cot * o, hang * o), tuple(rng.randint(60, 235) for _ in range(3)))
    for i, d in enumerate(duong):
        a = Image.open(d).convert("RGB")
        a.thumbnail((o, o))
        nen.paste(a, (i % cot * o + rng.randint(0, o - a.width), i // cot * o + rng.randint(0, o - a.height)))
    return nen


def bien_doi(anh, viec, rng):
    """Biến đổi nhẹ để model quen ảnh chụp nghiêng, tối, lệch màu."""
    anh = anh.convert("RGB")
    if viec == "photo" and rng.random() < 0.5:
        anh = anh.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        anh = anh.rotate(rng.uniform(-5, 5), expand=True, fillcolor=(90, 90, 90), resample=Image.BICUBIC)
    for loai, bien in ((ImageEnhance.Brightness, 0.3), (ImageEnhance.Contrast, 0.25), (ImageEnhance.Color, 0.25)):
        if rng.random() < 0.5:
            anh = loai(anh).enhance(rng.uniform(1 - bien, 1 + bien))
    return anh


def mat_mat(m, anh, dap_an, viec):
    """Sai số trung bình trên các token của câu trả lời."""
    tn = tin_nhan(thu_nho(anh, viec), viec)
    vao = m.dau_vao([tn])
    tok = m.xu_ly.tokenizer
    da = tok(dap_an + "<|im_end|>", add_special_tokens=False, return_tensors="pt")["input_ids"]
    n = da.shape[1]
    vao["input_ids"] = torch.cat([vao["input_ids"], da], 1)
    vao["attention_mask"] = torch.ones_like(vao["input_ids"])
    if "mm_token_type_ids" in vao:
        vao["mm_token_type_ids"] = torch.cat([vao["mm_token_type_ids"], torch.zeros_like(da)], 1)
    vao = vao.to(m.may)
    logits = m.model(**vao, logits_to_keep=n + 1, use_cache=False).logits[0, :-1].float()
    return torch.nn.functional.cross_entropy(logits, da[0].to(m.may))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("viec", choices=["receipt", "photo"])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--steps", type=int, default=0, help="chỉ chạy thử chừng này ảnh")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from peft.utils import get_peft_model_state_dict

    torch.manual_seed(42)
    rng = random.Random(42)
    dl = nap_du_lieu(a.viec)
    print({k: len(v) for k, v in dl.items()}, flush=True)
    m = VisionModel()
    ten = [n for n, l in m.model.named_modules()
           if isinstance(l, torch.nn.Linear) and "language_model" in n]
    m.model = get_peft_model(m.model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                                 target_modules=ten))
    m.model.gradient_checkpointing_enable({"use_reentrant": False})
    hoc = [x for x in m.model.parameters() if x.requires_grad]
    print(f"{sum(x.numel() for x in hoc) / 1e6:.1f} triệu tham số được học", flush=True)
    ra = GOC / "models" / f"{a.viec}_lora"
    tam = GOC / "models" / f"{a.viec}_checkpoint.pt"
    ra.parent.mkdir(exist_ok=True)

    opt = torch.optim.AdamW(hoc, lr=a.lr, weight_decay=0.01)
    vong = [mot_vong(dl["train"], rng) for _ in range(a.epochs)]
    if a.steps:
        vong = [vong[0][:a.steps]]
        dl["val"] = dl["val"][:4]
    DON = 8
    tong = sum(math.ceil(len(v) / DON) for v in vong)
    lich = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 20) * max(
        0.05, 0.5 * (1 + math.cos(math.pi * min(1, s / tong)))))
    bat_dau, tot, ghi = 0, 1e9, []
    if a.resume and tam.exists():
        c = torch.load(tam, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(m.model, c["lora"])
        opt.load_state_dict(c["opt"])
        lich.load_state_dict(c["lich"])
        bat_dau, tot, ghi = c["vong"], c["tot"], c["ghi"]
        print("Tiếp tục từ vòng", bat_dau + 1)

    for e in range(bat_dau, len(vong)):
        m.model.train()
        t0, cong, bo = time.time(), 0.0, 0
        for i, (duong, dap_an, _) in enumerate(vong[e]):
            anh = bien_doi(mo_anh(duong, rng), a.viec, rng)
            loss = mat_mat(m, anh, dap_an, a.viec)
            if not torch.isfinite(loss):
                bo += 1
                continue
            (loss / DON).backward()
            cong += loss.item()
            if (i + 1) % DON == 0 or i + 1 == len(vong[e]):
                torch.nn.utils.clip_grad_norm_(hoc, 1.0)
                opt.step()
                lich.step()
                opt.zero_grad(set_to_none=True)
            if (i + 1) % 100 == 0 or (a.steps and (i + 1) % 10 == 0):
                gb = torch.cuda.max_memory_reserved() / 2**30 if m.may == "cuda" else 0
                print(f"vòng {e + 1} {i + 1}/{len(vong[e])} loss {cong / (i + 1):.4f} "
                      f"{(time.time() - t0) / (i + 1):.2f}s/ảnh VRAM {gb:.1f}GB", flush=True)
        m.model.eval()
        with torch.no_grad():
            val = [mat_mat(m, Image.open(d), t, a.viec).item() for d, t, _ in dl["val"]]
        val = sum(val) / len(val)
        ghi.append([e + 1, round(cong / len(vong[e]), 4), round(val, 4), round(time.time() - t0)])
        print("Hết vòng", ghi[-1], "bỏ", bo, flush=True)
        if val < tot and not a.steps:
            tot = val
            m.model.save_pretrained(ra)
            print("Đã lưu bản tốt nhất vào", ra, flush=True)
        if not a.steps:
            torch.save({"lora": get_peft_model_state_dict(m.model), "opt": opt.state_dict(),
                        "lich": lich.state_dict(), "vong": e + 1, "tot": tot, "ghi": ghi}, tam)
            with open(OUTPUT / f"{a.viec}_training_log.csv", "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["epoch", "train_loss", "val_loss", "seconds"])
                w.writerows(ghi)


if __name__ == "__main__":
    main()
