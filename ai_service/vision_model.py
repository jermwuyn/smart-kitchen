"""Qwen3.5-2B đọc hóa đơn (T14) và nhìn ảnh nguyên liệu (T15).

Một model gốc, hai bản học thêm (LoRA) nạp chồng lên: "receipt" và "photo".
Model trả lời bằng các dòng ngắn thay vì JSON, vì ít chữ hơn thì trả lời nhanh hơn;
JSON đúng mẫu SRS do pipeline.py ghép lại nên không bao giờ sai cấu trúc.
"""
import math
import re

from PIL import Image

from .ingredients import ma_tu_ten_anh, tu_dien

MODEL_GOC = "Qwen/Qwen3.5-2B"
# Nhìn lại lần hai: chỉ hỏi tên, không hỏi số lượng, để trả lời ngắn và nhanh
DE_BAI_NHIN_LAI = ("Look at the photo and list the raw food ingredients and grocery items that are clearly visible.\n"
                   "Answer with one English name per line and nothing else. Example answer:\nbanana\ngreen apple\nbroccoli")
O_VUONG = 32  # model chia ảnh thành các ô 32x32
TOI_DA_DIEM = {"receipt": 720_000, "photo": 460_000}  # số điểm ảnh tối đa, hóa đơn chữ nhỏ nên cần hơn
DE_BAI = {
    "receipt": (
        "Read this Vietnamese receipt. List only the food and drink items that were bought, "
        "exactly as printed, one per line in the form: name | quantity | unit. "
        "Skip non-food goods, bags, discounts, VAT and totals. If there is no grocery food, write NONE."),
    "photo": (
        "List every raw food ingredient or grocery item you can clearly see in this photo, "
        "one per line in the form: English name | count. "
        "Do not list cooked dishes or things you are not sure about. If there is none, write NONE."),
}


def thu_nho(anh, viec, diem=None):
    """Giữ tỉ lệ, đưa về bội số của 32 và không vượt số điểm ảnh cho phép."""
    anh = anh.convert("RGB")
    ti_le = min(1.6, math.sqrt((diem or TOI_DA_DIEM[viec]) / (anh.width * anh.height)))
    rong, cao = (max(O_VUONG * 4, round(x * ti_le / O_VUONG) * O_VUONG) for x in anh.size)
    return anh.resize((rong, cao), Image.LANCZOS)


def tin_nhan(anh, viec):
    return [{"role": "user", "content": [{"type": "image", "image": anh},
                                         {"type": "text", "text": DE_BAI[viec]}]}]


def viet_dap_an(viec, mon):
    """Đáp án mẫu để dạy. mon: [(tên, số lượng, đơn vị)] hoặc [(tên tiếng Anh, số lượng)]"""
    if not mon:
        return "NONE"
    if viec == "receipt":
        return "\n".join(f"{t} | {q:g} | {u or '-'}" for t, q, u in mon)
    return "\n".join(f"{t} | {q}" for t, q in mon)


def _so(s, mac_dinh=1.0):
    m = re.search(r"\d+(?:[.,]\d+)?", s or "")
    return float(m.group().replace(",", ".")) if m else mac_dinh


def doc_tra_loi(viec, chu, do_chac=None):
    """Tách câu trả lời thành danh sách món. Dòng sai dạng thì bỏ, không đoán."""
    ra, da_co = [], {}
    for i, dong in enumerate(chu.strip().splitlines()):
        dong = dong.strip(" -*\t")
        cot = [c.strip() for c in dong.split("|")]
        ten = cot[0]
        if not ten or ten.upper() == "NONE" or len(ten) < 2 or len(ten) > 120:
            continue
        chac = do_chac[i] if do_chac and i < len(do_chac) else None
        if viec == "receipt":
            if len(cot) < 2:
                continue
            u = cot[2].lower() if len(cot) > 2 and cot[2] not in ("-", "") else None
            ra.append({"name": ten, "quantity": _so(cot[1]), "unit": u, "p": chac})
        else:
            ma = ma_tu_ten_anh(ten)
            if ma in da_co:
                continue
            mon = {"name": ten, "ingredient_id": ma, "quantity": _so(cot[1]) if len(cot) > 1 else 1.0,
                   "counted": len(cot) > 1 and bool(re.search(r"\d", cot[1])), "p": chac}
            if ma:
                da_co[ma] = mon
            ra.append(mon)
    return ra


class VisionModel:
    """adapters: {"receipt": thư mục LoRA, "photo": thư mục LoRA}. Bỏ trống thì dùng model gốc."""

    def __init__(self, adapters=None, thiet_bi=None):
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.torch = torch
        self.may = thiet_bi or ("cuda" if torch.cuda.is_available() else "cpu")
        self.xu_ly = AutoProcessor.from_pretrained(MODEL_GOC)
        self.xu_ly.tokenizer.padding_side = "left"
        # use_kernels=False: không tự tải thêm mã tăng tốc từ mạng lúc chạy
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL_GOC, dtype=torch.bfloat16, device_map=self.may, attn_implementation="sdpa", use_kernels=False)
        self.adapters = {}
        for viec, duong_dan in (adapters or {}).items():
            self.nap(viec, duong_dan)
        self.model.eval()
        self.dang_gop = None

    def gop(self, viec):
        """Cộng thẳng LoRA vào model để trả lời nhanh hơn; đổi việc thì trừ ra rồi cộng bản kia.
        Sai số làm tròn khi cộng trừ nhiều lần không tích lũy (đã thử 200 lần: 0,3%)."""
        if self.dang_gop == viec:
            return
        if self.dang_gop:
            self.model.base_model.unmerge_adapter()
            self.dang_gop = None
        if viec:
            self.model.set_adapter(viec)
            self.model.base_model.merge_adapter(adapter_names=[viec])
            self.dang_gop = viec

    def nap(self, viec, duong_dan):
        from peft import PeftModel

        if self.adapters:
            self.model.load_adapter(str(duong_dan), adapter_name=viec)
        else:
            self.model = PeftModel.from_pretrained(self.model, str(duong_dan), adapter_name=viec)
        self.adapters[viec] = str(duong_dan)

    def dau_vao(self, ds_tin_nhan, **kw):
        return self.xu_ly.apply_chat_template(
            ds_tin_nhan, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt", processor_kwargs={"padding": True}, **kw)

    def hoi(self, ds_tin_nhan, viec=None, toi_da=700):
        """Trả về [(câu trả lời, [độ chắc của tên món ở từng dòng])]"""
        torch = self.torch
        if self.adapters:
            self.gop(viec if viec in self.adapters else None)
            if viec not in self.adapters:
                with self.model.disable_adapter():
                    return self._sinh(ds_tin_nhan, toi_da)
        return self._sinh(ds_tin_nhan, toi_da)

    def _sinh(self, ds_tin_nhan, toi_da):
        torch = self.torch
        vao = self.dau_vao(ds_tin_nhan).to(self.may)
        with torch.inference_mode():
            ra = self.model.generate(**vao, max_new_tokens=toi_da, do_sample=False, repetition_penalty=None,
                                     return_dict_in_generate=True, output_logits=True)
        chuoi = ra.sequences[:, vao["input_ids"].shape[1]:]
        tok = self.xu_ly.tokenizer
        bo = {tok.pad_token_id, tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
        xs = torch.stack([torch.log_softmax(buoc.float(), -1).gather(1, chuoi[:, i:i + 1])[:, 0]
                          for i, buoc in enumerate(ra.logits)], 1).cpu()
        kq = []
        for h in range(chuoi.shape[0]):
            chu, chac, tong, trong_ten = "", [], [], True
            for t, lp in zip(chuoi[h].tolist(), xs[h].tolist()):
                if t in bo:
                    break
                doan = tok.decode([t])
                chu += doan
                if trong_ten and "|" not in doan and "\n" not in doan:
                    tong.append(lp)
                if "|" in doan:
                    trong_ten = False
                if "\n" in doan:
                    chac.append(math.exp(sum(tong)) if tong else None)
                    tong, trong_ten = [], True
            chac.append(math.exp(sum(tong)) if tong else None)
            # ghép token đa byte cho đúng dấu tiếng Việt
            ids = [t for t in chuoi[h].tolist() if t not in bo]
            kq.append((tok.decode(ids), chac))
        return kq

    def doc_anh(self, ds_anh, viec, toi_da=None, goc=False):
        """Nhận danh sách ảnh PIL, trả về danh sách món của từng ảnh."""
        toi_da = toi_da or {"receipt": 700, "photo": 250}[viec]  # chặn model gốc lặp lại mãi một tên
        ds = [tin_nhan(thu_nho(a, viec), viec) for a in ds_anh]
        return [doc_tra_loi(viec, chu, chac) for chu, chac in self.hoi(ds, None if goc else viec, toi_da)]

    def xac_nhan(self, anh, ten):
        """Hỏi model gốc từng món "có thấy rõ X không?", trả xác suất "Yes" của từng món."""
        torch, ra = self.torch, []
        yes, no = (self.xu_ly.tokenizer.encode(t, add_special_tokens=False)[0] for t in ("Yes", "No"))
        for i in range(0, len(ten), 6):
            tn = [[{"role": "user", "content": [
                {"type": "image", "image": anh},
                {"type": "text", "text": f"Is there real {t} clearly visible in this photo? Answer Yes or No."}]}]
                for t in ten[i:i + 6]]
            vao = self.dau_vao(tn).to(self.may)
            with torch.inference_mode():
                cuoi = self.model(**vao, logits_to_keep=1).logits[:, -1].float()
            ra += torch.softmax(cuoi[:, [yes, no]], -1)[:, 0].tolist()
        return ra

    def nhin_lai(self, anh, da_co, toi_da=60, diem_xac_nhan=230_000, chi_ten=True):
        """Nhìn lại bằng model gốc để tìm món bản đã học bỏ sót trong cảnh nhiều món.

        Trả các món chưa có trong da_co, kèm "yes": xác suất model gốc xác nhận có thấy món đó.
        """
        if chi_ten:
            tn = [{"role": "user", "content": [{"type": "image", "image": thu_nho(anh, "photo")},
                                               {"type": "text", "text": DE_BAI_NHIN_LAI}]}]
            chu, chac = self.hoi([tn], None, toi_da)[0]
            mon = doc_tra_loi("photo", chu, chac)
        else:
            mon = self.doc_anh([anh], "photo", toi_da=toi_da, goc=True)[0]
        them = {m["ingredient_id"]: m for m in mon if m["ingredient_id"] and m["ingredient_id"] not in da_co}
        if not them:
            return []
        self.gop(None)
        ten = [tu_dien()[ma]["nameEn"] for ma in them]
        nho = thu_nho(anh, "photo", diem_xac_nhan)
        if self.adapters:
            with self.model.disable_adapter():
                p = self.xac_nhan(nho, ten)
        else:
            p = self.xac_nhan(nho, ten)
        return [{**m, "yes": x} for m, x in zip(them.values(), p)]
