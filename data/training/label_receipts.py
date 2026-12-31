"""T32, bước 4: gán nhãn hóa đơn siêu thị thật để dạy model đọc hóa đơn (T14).

Nguồn: Kaggle hpgiakhang1405/vietreceipt-ocr, 2.530 ảnh hóa đơn Việt Nam (MC-OCR 2021 và
UIT-MLReceipts). Bộ này có sẵn vị trí và chữ của từng vùng do người gõ lại, nên script không
phải tự đọc ảnh, chỉ cần:
  1. xoay ảnh cho thẳng, ghép các vùng chữ thành từng dòng;
  2. tách dòng hàng, tính số lượng (chỉ tin khi số lượng x đơn giá = thành tiền);
  3. phân loại mỗi dòng: đồ ăn, không phải đồ ăn (dầu gội, túi...), hay không phải mặt hàng;
  4. gắn mã nguyên liệu nếu có.
Hóa đơn quán nước, nhà sách được giữ làm mẫu "không có gì để nhập kho".

Chạy ở thư mục gốc của repo:  python data/training/label_receipts.py
Kết quả: output/receipt_labels.jsonl   mỗi dòng một hóa đơn (chỉ tên hàng, không có thông tin cá nhân)
         output/receipt_names.csv      tên hàng in trên hóa đơn -> mã, dùng thêm cho T16
         images/receipts/              ảnh đã xoay thẳng (không đưa lên git)
"""

import collections
import csv
import json
import math
import random
import re
import sys
import unicodedata
import zipfile
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")
THU_MUC = Path(__file__).resolve().parent
OUTPUT = THU_MUC / "output"
ANH = THU_MUC / "images" / "receipts"
FILE_MA = THU_MUC.parent / "ingredients" / "ingredient_ids.json"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/hpgiakhang1405/vietreceipt-ocr"
SO_MAU_TRONG = 170  # số hóa đơn không phải siêu thị giữ làm mẫu rỗng
CANH_DAI = 1536


# ---------- 1. Ghép vùng chữ thành dòng ----------
def bd(s):
    s = unicodedata.normalize('NFD', s.lower()).replace('đ', 'd')
    return ''.join(c for c in s if not unicodedata.combining(c))


def lines(o):
    # xoay theo hướng chữ phổ biến, gộp vùng cùng hàng
    B = []
    for r in o:
        p = r['polygon']
        if len(p) < 4 or not r['text'].strip():
            continue
        w = math.hypot(p[1][0] - p[0][0], p[1][1] - p[0][1])
        a = math.atan2(p[1][1] - p[0][1], p[1][0] - p[0][0])
        B.append((p, r['text'].strip(), w, a))
    if not B:
        return []
    s = sum(w * math.sin(a) for _, _, w, a in B)
    c = sum(w * math.cos(a) for _, _, w, a in B)
    A = math.atan2(s, c)
    R = []
    for p, t, w, a in B:
        cx = sum(q[0] for q in p) / len(p)
        cy = sum(q[1] for q in p) / len(p)
        h = math.hypot(p[3][0] - p[0][0], p[3][1] - p[0][1])
        x = cx * math.cos(A) + cy * math.sin(A)
        y = -cx * math.sin(A) + cy * math.cos(A)
        R.append([x - w / 2, y, h, t])
    R.sort(key=lambda r: r[1])
    L = []
    for r in R:
        if L and abs(r[1] - sum(q[1] for q in L[-1]) / len(L[-1])) < 0.5 * min(
            r[2], sorted(q[2] for q in L[-1])[len(L[-1]) // 2]
        ):
            L[-1].append(r)
        else:
            L.append([r])
    return [' '.join(q[3] for q in sorted(l)) for l in L]


KW = re.compile(r'hoa don|phieu|thanh toan|tong|tien mat|cam on|don gia|t\.? ?tien|gia ban|hen gap')


def score(L):
    t = [bd(l) for l in L]
    s = sum(bool(KW.search(l)) for l in t) * 0.3
    h = [i for i, l in enumerate(t) if re.search(r'gia ban|don gia|hoa don ban|phieu (thanh|tinh)|\bsl\b', l)]
    f = [i for i, l in enumerate(t) if re.search(r'tong tien|tong cong|tien mat|cam on|cong tien', l)]
    if h and f:
        s += 5 * (1 if min(h) < min(f) else -1)
    s += len(L) * 0.12 - max((len(l) for l in L), default=0) * 0.01
    return s


def rot(o, k, W, H):
    f = [lambda x, y: (x, y), lambda x, y: (y, W - x), lambda x, y: (W - x, H - y), lambda x, y: (H - y, x)][k]
    out = []
    for r in o:
        P = [f(*p) for p in r['polygon']]
        if len(P) < 4:
            continue
        # sắp lại góc: trái trên trước
        c = (sum(p[0] for p in P) / len(P), sum(p[1] for p in P) / len(P))
        P = sorted(P, key=lambda p: math.atan2(p[1] - c[1], p[0] - c[0]))[:4]
        out.append({'polygon': P, 'text': r['text']})
    return out


# ---------- 2. Tách dòng hàng và số lượng ----------
STOP = re.compile(
    r'^(tong|cong tien|thanh toan|tien mat|tien khach|\(gia|khach tra|cong hang|cong:|so luong hang|giam gia|chiet khau|da giam)'
)
HEAD = re.compile(r'(mat hang|ten hang|\bsl\b|don gia|gia ban|san pham|ten mon|thanh tien|t\.? ?tien|phieu tinh tien|dvt)')
SKIP = re.compile(
    r'^(gia (dang ky|ban|goc|tri)|vat ?\d|giam|km|khuyen mai|nhan vien|ngay|so ct|quay|thu ngan|co gia tri|quay:|so hd|thoi gian|gio|ban:|sdt)|vat\d\d%'
)


def items(L):
    n = [bd(l) for l in L]
    h = [i for i, l in enumerate(n) if HEAD.search(l)]
    if not h:
        return None
    st = h[0]
    e = next((i for i in range(st + 1, len(L)) if STOP.search(n[i])), len(L))
    R = []
    # đầu cột có thể ở 2 dòng
    for i in range(st + 1, e):
        l = L[i]
        if HEAD.search(n[i]) and len(l) < 60 and not re.search(r'\d{3}', l):
            R = []
            continue
        if SKIP.search(n[i]):
            if R:
                R[-1]['num'].append(l)
            continue
        if len(re.findall(r'[^\W\d_]', l)) < 4 or re.fullmatch(
            r'[\d\s.,]*(cai|goi|hop|cha|lon|kg|tui|vi|chai|bich|lo|que|cay|qua|tuyp|hu|bich|loc|thung|ly|phan|m|s|l|vnd|d)[\d\s.,]*(vnd|d)?',
            n[i],
        ):
            if R:
                R[-1]['num'].append(l)
            continue
        R.append({'line': l, 'num': []})
    return R


def name(l):
    l = re.sub(r'^\s*[A-Za-z]?\d{8,14}\s*|\s*\d{9,14}\s*$', '', l)
    l = re.sub(r'^\s*\(?\d{1,3}\)?\s*(VAT\s?\d+%?|\d{8,10})\s*', '', l)
    l = re.sub(r'^\s*\d{1,2}[.\s]\s*(?=[^\d\s])', '', l)
    l = re.sub(r'\s*\d[\d.,\s]*(đ|d)?\s*/\s*KG.*$', '', l, flags=re.I)
    l = re.sub(r'\s*nh[aâ]n vi[eê]n.*$', '', l, flags=re.I)
    m = re.search(r'\s(\d+([.,]\d+)*\s*(/KG)?\s*x?\s*)+(KG)?\s*(đ|d)?$', l)
    if m and re.search(r'\d[.,]\d{3}', m.group()):
        l = l[: m.start()]
    return re.sub(r'\s+(NT|NG)$', '', l).strip(' .-')


def nums(s):
    out = []
    for m in re.finditer(r'(?<![\w])(\d{1,3}(?:[.,]\s?\d{3})+(?:[.,]00)?|\d+[.,]\d{1,3}|\d+)(?![\w%])', s):
        x = m.group(1).replace(' ', '')
        if len(re.sub(r'\D', '', x)) >= 8:
            continue
        c = []
        if re.fullmatch(r'\d{1,3}([.,]\d{3})+[.,]00', x):
            c.append(float(re.sub(r'\D', '', x[:-3])))
        elif re.fullmatch(r'\d{1,3}([.,]\d{3})+', x):
            c.append(float(re.sub(r'\D', '', x)))
            if re.fullmatch(r'\d{1,2}[.,]\d{3}', x):
                c.append(float(x.replace(',', '.')))
        else:
            c.append(float(x.replace(',', '.')))
        out.append((x, c))
    return out


U = [
    ('kg', r'\bkg\b'),
    ('gói', r'\bgoi\b'),
    ('hộp', r'\bhop?\b'),
    ('chai', r'\b(cha|chai)\b'),
    ('lon', r'\blon\b'),
    ('bịch', r'\bbich\b'),
    ('túi', r'\btui\b'),
    ('vỉ', r'\bvi\b'),
    ('lốc', r'\bloc\b'),
    ('quả', r'\bqua\b'),
]


def qty(line, num):
    # q*gia = thanh tien (cho phép giá giảm: lấy bộ khớp nào có tiền >=500)
    n = nums(' '.join(num))
    tail = re.sub(r'^\d{8,14}', '', line)
    nn = n if n else nums(tail)
    if num and re.search(r'/\s*KG\s*x', line, re.I):
        nn = nums(re.sub(r'.*?/\s*KG', '', line, flags=re.I)) + n
    m = re.search(r'x\s*(\d+[.,]\d+)\s*KG', line, re.I) or re.search(r'(\d+[.,]\d{2,3})\s*KG\b', ' '.join(num), re.I)
    if m:
        return float(m.group(1).replace(',', '.')), 'kg', True
    best = None
    for i, (a, A) in enumerate(nn):
        for q in A:
            if not (0 < q < 200):
                continue
            for j, (b, P) in enumerate(nn):
                for p in P:
                    if j == i or p < 500:
                        continue
                    for k, (c, T) in enumerate(nn):
                        if k in (i, j):
                            continue
                        for t in T:
                            if t >= 300 and abs(q * p - t) <= max(1.5, 0.006 * t):
                                s = (j != k, -abs(i - j))
                                if best is None or s > best[0]:
                                    best = (s, q)
    if best:
        q = best[1]
        return (int(q) if q == int(q) else q), ('kg' if q != int(q) else None), True
    return 1, None, False


# ---------- 3. Phân loại và gắn mã. Xét từ trên xuống, dòng đầu tiên khớp thắng. ----------
NF = re.compile(
    r"""\b(bvs|kdr|kr|dg|srm|gvs|nrc|nrt|ng ariel|bg|dep|khan|k uot|kgiay|giay (an|can|rut|uot|ve sinh|giat)|giay bac|bot giat|nuoc (giat|xa|rua|tay|lau)|nxu|nxv|sua (tam|rua|rt)|tam (tre|bong|nhua|v|goi)|tam bong|tam x xap|ban chai|bcdr|bcr|kem (danh|chong)|xa (vai|comfort|downy|bong)|x a|xb|lan (xmen|romano|ngan|gervenne)|bim (bobby|dan|huggi|huggies|quan)|ta quan|mieng lot|bobby|huggies?|tampon|diana|laurier|laurdem|sofy|whisper|kotex|colgate|closeup|sensodyne|listerine|lifebu?oy|lifebouy|lux|dove|clear|sunsilk|romano|x ?men|xmen|tresemme|pantene|rejoice|enchant\w*|hazeline|vaseline|nivea|ponds?|biore|senka|oxy|micella\w*|toilet|sunlight|downy|comfort|omo|ariel|surf|aba|ajax|cif|vim|wim|duck|gift|lix|glade|ambipur|thuoc|tl thang|thang long|vinataba|555|bat lua|pin|doi pin|pindua|tui (bong|dung|rac|tmart|bat|nilon|nylon|xop)|bao (cao su|tay)|gang tay|tay (bon|javel|nha)|the (dt|tin)|vietlott|ao (mua|lot)|quan (lot|ao)|vo ke|vpp|but|tap 20|dao cao|gillette|luoi (cao|rua)|dc xap|chen|dia nhua|ly da|coc (dung|giay|tt)|bo coc|khan|muoi? ong hut|chao chong|ro inox|khuon|hop (nhua|dung|giay)|kitchen dao|phan (bo|huu)|hat giong|h giong|cot toc|mat na|bong (tam|tay|phan)|jomi|ipek|scotch|keo (sieu dinh|me|dan)|striking|keratin|dau goi|sap (vuot|thom)|dt|zalo|thuc an cho|hinh dai|tpbs|ddvs|lactacyd|dnv|nahas|ntay|st (hazeline|dr|lai|enchan\w*|bao ve)|sdt|rtai|lip 05|vm ?h(ome)?|vmhome|pigeon|bio care|cs but|muoi rua|binh (giu|nuoc)|moc treo|ket|o thoi|okamura|vi (chan|lot) bep|izi home|nls|treo|zippo|cool air|watersilk|satra eco|bon cau|giun|kx dove|dx|lucklady|mamamy|nuna|valisa|dan ong|bin (con|panasonic)|bic|familar|familiar|gervenne|loreal|ngoc chau|p s|yoosun|okay|power 100|thai (tui|trang|chai)|khau trang|cd pha|do choi|con (thu|tho)|pokemon do|nen thom|clean|binh sua|tay trang|x a bong|lfb|harmony|vo ke)\b""".replace(
        "\n", ""
    )
)
FOODNF = re.compile(r'giay sa te|muoi ot|giay eufood.*xx|my giay|mi miliket')
JUNK = re.compile(
    r"""^(\d|[a-z]?\d+ )?.{0,3}$|hoa don|khach|cam on|hen gap|tong|thanh toan|tien (mat|thua|chiet|thanh|tra|thue)|chiet khau|giam gia|\bdisc\b|coupon|membership|payment|change due|sub ?total|\btotal\b|^cash|so luong|don gia|gia (goc|song|tien|chiet)|t quang ninh|\bnv\b|nvbh|^nh.. vien|^nhan v|hotline|zalo pay|momo$|email|www|\btel\b|\bfax\b|dien thoai|dia chi|sieu thi|mega market|\baeon\b|ma (so|sd|nhan|phieu|don)|pos ?\d|rcpt|store|phieu (tinh|tien)|phi 0|^\d+ [\d ]*kg|^\d[\d ]*x \d|quy dinh|doi tra|quyen loi|tu choi|khao sat|bill|gtgt|quan ly|hom nay|phuong thuc|^phuong|^p dong hoa|^tp |tai khoan|big ?xu|so du|diem|iem (da|chua|phat|kh)|phat sinh|trong ngay|thank|welcome|seri|so (gd|dt|hd|tien|du)|passwifi|cong hoa|doc lap|^item food|cosmetics|conditions|underwear|cong ty|cty|dty|tnhh|dai dien|chung toi|van gia|yeu cau|le duong|kfc viet nam|familymart|satrafoods|^(cai|goi|chiec|hop|kg|l pcs|lon|thanh|long|classic \w+|tonic|reeee+|oing.*|ien .*|len .*|en khach.*|disc.*|ong (so|cong|ba).*|dung (chua|de).*|vato5|zzz.*|hinh buom|homd|pat10z|o0g.*|cng tien.*|t cong|t suat.*|hoa on.*|huo?bien.*xx|bai chan|coc|i cha|i goi|lo trang|nhah vien.*|nham vien.*|ngay .*|qty .*|h ngay.*|y 04.*|vat san pham|unit|cu|shif.*xx|deal.*|ghi chu.*|han su dung.*|than ngoai.*xx|vm qnh.*|vm ma.*|vmc? .*xx|soup|strom glade.*|sia goct?|gla goc.*|phe dui.*xx|qua tang (phieu|banh|hat).*|quy khach.*|xuat hoa.*|the dien.*|luu y.*|ly do.*|co quyen.*|theo .*|bien nhan.*|e gia.*|6ia.*|a theo.*|item.*|don vi.*|cham gia|e p1z.*|trung tam.*|num .*vu.*|chi tiet.*|hi tiet.*|ni tiet.*|tiet .*|tham gia.*|thoi han.*|ap dung.*|7 closed.*|jse.*|cs (nuoc|quay).*|wellness.*|the.*visa|khi .*|de nghi.*|dat trong.*xx|combo \d.*|t trien)$""".replace(
        "\n", ""
    )
)
# Món ăn liền/nấu sẵn vẫn là thực phẩm nhưng không có mã
R = [  # (mẫu, trừ, tên chuẩn)
    (
        r'sot|xot|ssh|gvhc|gia vi|nem san|snack|bim ?bim|\bbim\b|keo|keq|ked|chupa|haribo|kem (?!whip|sua tuoi whip|tuoi|dac)|\bkem ca\b|kitkat|socola|snickers|thach|rau cau|pudding|nuoc ep|\bn ep\b|tra |ntk|ntl|nestea|\bc2\b|fuze|sting|pepsi|coca|7up|7 up|fanta|mirinda|sprite|redbull|red bull|bia|ken lon|strongbow|chao (?!chong)|heo ham|tuna|hop 48|lay s|layos|ostar|o star|oishi|poca|rong bien',
        r'mayon|mayo|nam huong|tau hu|dau hu|tra xanh bot|tam kho|chien gion|spaghetti\b.*pietro|thit tuoi|chao mon',
        None,
    ),
    (
        r'grow|dielac|ngu coc|^banh que|bun mam|ngk want|an vat|com ngheu|thanh cua|bung ca hoi|banh khoai tay|canh ngo|hong tra|ca phe|cafe|nescafe',
        None,
        None,
    ),
    (r'len men', None, None),
    (r'gao st|xx heo|hat nem', None, '@'),
    (r'banh (bao|gao|tet|chung|gio|da cua|cuon)|banh trung|banh phong', None, None),
    (r'(c p|cp|mml|vissan|coop)? ?(thit )?ba (roi|chi|r0i)', r'nuong|bo my|xong khoi|ba chi bo', 'Thịt ba chỉ'),
    (r'thit.*xong khoi|than heo xong khoi|ba (roi|chi).*(xong khoi|xkhoi)', None, 'Thịt xông khói'),
    (r'thit heo xay|nac heo xay|thit xay|heo xay', r'hop', 'Thịt heo xay'),
    (r'nac dam|nac vai|thit vai heo', None, 'Thịt nạc dăm'),
    (r'suon non|sun non', None, 'Sườn non'),
    (r'suon (gia|cot|heo|que)|cot ?let|cotlet|suon vai|sun gia', r'mi |mien|huong|chao|mikochi|vi suon|bot', 'Sườn heo'),
    (r'xu[dn]*ng (ong|duoi|heo|que|co|bay)|cp xu', None, 'Xương heo'),
    (r'(chan )?gio (song)', None, 'Giò sống'),
    (r'chan gio|bap gio|mong gio|bap gio heo|gio heo', r'khoi|bun', 'Giò heo'),
    (r'(thit )?tai heo', None, 'Tai heo'),
    (r'gan heo', r'pate', 'Gan heo'),
    (
        r'nac (than|heo|mong)|thit dui heo|dui heo|mong (heo|san)|thit (heo|lon)\b(?! hop)|nac dui|thit than|thit be .*xx',
        r'xay|hop|nem|vien|xong|banh|mien|mi |pate|ha long|huong',
        'Thịt heo',
    ),
    (r'bo xay|thit bo xay', None, 'Thịt bò xay'),
    (r'bap bo', None, 'Bắp bò'),
    (
        r'ba chi bo|bo (lat|kg|bit)|dui (bittet )?bo|thit bo\b|than (ngoai )?bo|gu bo|nam bo|bittet bo|bo uc|bo my\b',
        r'burger|salad|nhat anchor|lat nhat|n0|banh|mi |bun|pho',
        'Thịt bò',
    ),
    (r'canh (toi )?ga', None, 'Cánh gà'),
    (r'chan ga', None, 'Chân gà'),
    (r'uc ga|u c ga', r'xuong uc', 'Ức gà'),
    (r'xuong (uc )?ga', None, None),
    (r'nam dui ga', None, 'Nấm đùi gà'),
    (r'(ma )?(dui|duoi|\bui) (toi |goc |go |ga)|ma dui ga|dui ga', r'chien', 'Đùi gà'),
    (r'(^|cp )(ga (ta|nguyen|dai|cong|tam)|file ga|thit ga)|\bui ga|ga nguyen con', r'xe cay|kho|bong|ac ga', 'Thịt gà'),
    (r'thit vit|vit nguyen', None, 'Thịt vịt'),
    (r'^ech|thit ech', None, 'Thịt ếch'),
    (r'xuc ?xich|xx (cao|ponnie)|xxich|xxtt|xx heo|cao ?boi xx', r'banh|bac', 'Xúc xích'),
    (r'lap xu', None, 'Lạp xưởng'),
    (r'cha lua chay', None, 'Chả lụa chay'),
    (r'cha lua|gio lua', None, 'Chả lụa'),
    (r'jambon|thit nguoi|dam bong', None, 'Thịt nguội'),
    (r'^cha ca|^ca (vien|chien)', None, 'Chả cá'),
    (r'^cha bong|ruoc heo|heo cha bong', None, 'Chà bông'),
    (r'kim ?chi', r'mi |snack|bot|star|hop dung|han quoc 100', 'Kim chi'),
    (r'trung vit muoi', None, 'Trứng vịt muối'),
    (r'trung vit bac', None, 'BT'),
    (r'trung vit', None, 'Trứng vịt'),
    (r'(trung )?chim cut|trung cut', None, 'Trứng cút'),
    (r'^(bh |\d+ |vat\d+ |s )*(trung|tr) ga|trung ga\b', r'non ', 'Trứng gà'),
    (r'sua dac|\bsdc?d?\b (ong|nspn|co|hoan|n)|\bsdac\b|sdcd|sd ong|ong tho|kem dac', None, 'Sữa đặc'),
    (
        r'(sua chua|schua|\bsca\b|sc (th|nha|c |star|dutch)|suachua)',
        r'\buong|lifkun|kem|thach|yoyo|susu|kun|well? yo|deo|chanh$|trai cay huong',
        'Sữa chua',
    ),
    (
        r'(sttt|\bstt\b|stuoi|sua (tuoi|tiet|tt|ttt|thanh|dan bo|bich|tui|th |cghl|moc|ba vi|vnm|da lat|nuti|nuoc cghl|fino|chua th)|fino|^th (co|it|khong)|sbvnm|sn vnm|sua (goi )?dalat|suatt|scu l thamilk|dalatmilk|sua dinh duong)',
        r'milo|dau\b|socola|scl|vani|huong|trai cay|chuoi|men|nanh|topkid|so co la|1ten|kem',
        'Sữa tươi',
    ),
    (r'phe? ?o? ?mai|pho ?mat|pho mai', r'banh|snack|xuc|mi |sua|lay|tok|xop|takoyaki|gery|heo|b ', 'Phô mai'),
    (r'^(bo lat|bo nhat|bo anchor)', None, 'Bơ lạt'),
    (r'whipping', None, 'Kem whipping'),
    (r'^(tom (the|su|tuoi|cang|sinh)|tom kg)', None, 'Tôm'),
    (r'tom kho', r'mi|nuoi', 'Tôm khô'),
    (r'^muc (nang|ong|tuoi|la|trung|kg)|^rau muc', None, 'Mực'),
    (r'ngheu', None, 'Nghêu'),
    (r'oc buou|oc buu', None, 'Ốc bươu'),
    (r'bach tuoc', r'xuc|nuong an', 'Bạch tuộc'),
    (r'ca loc', None, 'Cá lóc'),
    (r'ca hoi', r'dau|mam|bung an|u2|nuoc', 'Cá hồi'),
    (r'ca dieu hong', r'^canh', 'Cá diêu hồng'),
    (r'ca thac lac', None, 'Cá thác lác'),
    (r'ca nu[cg]', None, 'Cá nục'),
    (r'^ca thu', None, 'Cá thu'),
    (r'^ca ngu(?! .*(xot|ngam|juan))', None, 'Cá ngừ'),
    (r'^ca ro\b', r'phi', 'Cá rô'),
    (r'^ca (tram)', None, 'Cá trắm'),
    (r'^ca chep', None, 'Cá chép'),
    (r'ca (ba sa|bas|tra)\b', None, 'Cá basa'),
    (r'ca rot', None, 'Cà rốt'),
    (r'khoai ?tay', r'mi |snack|que|slide|vi |star|ong|k tay kids', 'Khoai tây'),
    (r'khoai lang', r'say', 'Khoai lang'),
    (r'khoai mon?\b', r'^canh|kem', 'Khoai môn'),
    (r'khoai mi\b', None, 'Khoai mì'),
    (r'cu cai trang', None, 'Củ cải trắng'),
    (r'cu den', None, 'Củ dền'),
    (r'cu san', None, 'Củ sắn'),
    (r'su hao', None, 'Su hào'),
    (r'su su\b', None, 'Su su'),
    (r'ca ?chua', r'snack|xot|sot|tuong|ngu|hop', 'Cà chua'),
    (r'dua (leo|chuot)', r'cocktail|dam|bao tu', 'Dưa leo'),
    (r'bi (do|o)\b', r'sandwich|^canh|tao bi', 'Bí đỏ'),
    (r'bi ngoi', None, 'Bí ngòi'),
    (r'bi (xanh|dao)\b', r'h giong|^canh|tra|nuoc', 'Bí đao'),
    (r'^bau', None, 'Bầu'),
    (r'kho qua|muop dang', None, 'Khổ qua'),
    (r'^muop', None, 'Mướp'),
    (r'ca tim\b', None, 'Cà tím'),
    (r'dau bap', None, 'Đậu bắp'),
    (r'dau ?(co ?ve|que)', None, 'Đậu que'),
    (r'dau dua', None, 'Đậu đũa'),
    (r'dau ha lan', r'phong', 'Đậu hà lan'),
    (r'^bap (trung|sieu|my|ngot|non|nep|cap|trai)|^ngo (ngot|nep|my)', r'non|say|rang|bo', 'Bắp'),
    (r'bap non|ngo bao tu', None, 'Bắp non'),
    (r'\bot chuong|\bot ngot', None, 'Ớt chuông'),
    (r'bap cai tim', None, 'Bắp cải tím'),
    (r'(bap )?cai thao|c thao', r'kim ?chi', 'Cải thảo'),
    (r'bap cai', None, 'Bắp cải'),
    (r'cai (thia|chip)', None, 'Cải thìa'),
    (r'cai (ngot|ngong)', None, 'Cải ngọt'),
    (r'(bong|sup lo) (cai )?(xanh)', None, 'Bông cải xanh'),
    (r'(bong|sup lo) (cai )?(trang)', None, 'Bông cải trắng'),
    (r'cai (be|xanh)\b', None, 'Cải bẹ xanh'),
    (r'(cai )?bo xoi', None, 'Cải bó xôi'),
    (r'rau muong|^muong', None, 'Rau muống'),
    (r'mong ?t[od]i', None, 'Rau mồng tơi'),
    (r'rau den', None, 'Rau dền'),
    (r'rau ngot', None, 'Rau ngót'),
    (r'tan o\b|cai cuc', None, 'Rau tần ô'),
    (r'xa (la|1a)ch|xalach', r'xoong|salad', 'Xà lách'),
    (r'^(\w+ )?gia (do|dau|song)\b|^gia kg', None, 'Giá đỗ'),
    (r'mang tay', None, 'Măng tây'),
    (r'mang chua', None, 'Măng chua'),
    (r'^mang (tuoi|cu|cat)', None, 'Măng tươi'),
    (r'bac ha', r'keo|kdr|yomost|kr', 'Bạc hà'),
    (r'can tau|can ta', None, 'Cần tàu'),
    (r'can tay', None, 'Cần tây'),
    (r'^he\b|la he', None, 'Hẹ'),
    (r'hanh tay', r'bim', 'Hành tây'),
    (r'rau mam', None, 'Rau mầm'),
    (r'dua cai|cai chua|dua chua', r'mi ', 'Dưa cải chua'),
    (r'nam (rom)', None, 'Nấm rơm'),
    (r'^nam huong', None, 'Nấm hương'),
    (r'nam (meo)|moc nhi', None, 'Nấm mèo'),
    (r'nam kim', None, 'Nấm kim châm'),
    (r'nam bao ngu|nam so', None, 'Nấm bào ngư'),
    (r'nam mo\b', None, 'Nấm mỡ'),
    (r'hanh (la|1a)\b|^hanh hoa', None, 'Hành lá'),
    (r'hanh (tim|cu)', r'mi ', 'Hành tím'),
    (r'hanh phi', None, 'Hành phi'),
    (r'^toi (bong|cu|ta|tep|xay|ly|kg|co)|^toi$', None, 'Tỏi'),
    (r'^(\d+ )?gung (?!.*muoi)', None, 'Gừng'),
    (r'^rieng', None, 'Riềng'),
    (r'^nghe\b', None, 'Nghệ'),
    (r'^sa (cay|l1|tuoi|kg|bo)|\bsa tuoi', None, 'Sả'),
    (r'\bot (hiem|sung|xanh|do kg|chi thien)|ot hien|^ot kg|trau sung ot', r'cha|rong', 'Ớt'),
    (r'ngo ri|mui ta|^rau mui', None, 'Ngò rí'),
    (r'ngo gai|mui tau', None, 'Ngò gai'),
    (r'^(rau )?ngo om|rau om', None, 'Rau om'),
    (r'rau ram', r'mi', 'Rau răm'),
    (r'hung que', None, 'Húng quế'),
    (r'hung lui', None, 'Húng lủi'),
    (r'tia to', None, 'Tía tô'),
    (r'thi la', None, 'Thì là'),
    (r'la lot', None, 'Lá lốt'),
    (r'^(\w+ )?chanh (co|khong|kg|tuoi|khong hat)|^rc chanh|vineco chanh', None, 'Chanh'),
    (r'^(tac|quat) (trai|kg)|^tac\b', None, 'Tắc'),
    (r'^thom |^dua (mat|queen|kg)', r'xx', 'Thơm'),
    (r'^chuoi? (gia|cau|vang|su|coop|kg|tieu|tay)|^chuo gia|^chuoi', r'giong bau|banh|say', 'Chuối'),
    (r'^(vmnk |\d+ )*tao\b(?! bien)', r'nuoc|say|do hop', 'Táo'),
    (r'^cam (cara|sanh|xoan|vang|uc|navel|kg|my)', None, 'Cam'),
    (r'^xoai', r'say', 'Xoài'),
    (r'^dau tay', None, 'Dâu tây'),
    (r'du du', None, 'Đu đủ'),
    (r'dua hau', r'keo|pie|kem|dau', 'Dưa hấu'),
    (r'nho (do|den|xanh|mau|mi|kg)', r'kem|sua|keo', 'Nho'),
    (r'^bo (sap|034|booth|trai)', None, 'Trái bơ'),
    (r'nuoc dua|dua xiem|dua tuoi|dua non|dua dua', r'tao|xoai|bot|kem', 'Nước dừa tươi'),
    (r'chanh day|chanh leo', r'nuoc|kem|tra|fru', 'Chanh dây'),
    (r'kiwi', None, 'Kiwi'),
    (r'sau rieng', r'banh|kem', 'Sầu riêng'),
    (r'(dau|tau) (hu|phu).*(non|mem|trung)', None, 'Đậu hũ non'),
    (r'dau hu.*chien', None, 'Đậu hũ chiên'),
    (r'(dau|tau) (hu|phu)\b|au hu non', r'ca\b', 'Đậu hũ'),
    (r'(hat )?(dau phong|lac)\b(?!.*(muc|cot dua|snack|da ca|dau ha))', r'keo|rang|banh', 'Đậu phộng'),
    (r'dau xanh', r'banh|chao|kem|khoai|luong|gia', 'Đậu xanh'),
    (r'dau do\b|dau do hat', r'banh|kem|chao', 'Đậu đỏ'),
    (r'dau den', r'chao', 'Đậu đen'),
    (r'hat dieu', None, 'Hạt điều'),
    (r'hanh nhan', r'kem|sua|sdn|tpbs', 'Hạnh nhân'),
    (r'gao nep|nep (thom|cai)|bao minh nep', None, 'Gạo nếp'),
    (r'^(\d+ )?gao|gao (phuc|vinh|thom|nhat)|tam thom dien|gao lut|gao dien', r'banh|nuoc', 'Gạo'),
    (r'bot nep', None, 'Bột nếp'),
    (r'bot gao', None, 'Bột gạo'),
    (r'bot mi', r'chien', 'Bột mì'),
    (r'bot nang', None, 'Bột năng'),
    (r'bot bap', None, 'Bột bắp'),
    (r'bot chien xu', None, 'Bột chiên xù'),
    (r'(bot|dot) (chie|tam ?kho|chien)|tamkho|tam kho', None, 'Bột chiên giòn'),
    (r'^(banh )?mi y\b|spaghetti', r'omachi|xot|sot|cao boi', 'Mì ý'),
    (r'^nui|^nuoi', None, 'Nui'),
    (r'mien (dong|kho)', None, 'Miến'),
    (r'(^|\d )bun (tuoi|gao|kho|soi|khuong|sach)|bun sach|^t2 bun tuoi', None, 'Bún'),
    (r'banh pho', None, 'Bánh phở'),
    (r'banh trang|btrang', None, 'Bánh tráng'),
    (r'banh mi|banh my|baguette|sandwich|kd sandwich', r'trung$|kem sand|sandwich trung', 'Bánh mì'),
    (
        r'\b(mi|my) (an|goi|hao|ha0|haghao|kokomi|omachi|3|ga|lau|ly|coc|cung|gau|xao|siu|sickay|to|vifon|modern|reeva|nong|al|hit|tom|ao|de|omi|miliket|giay|kim|aone|a|chinsu|tgmi|dinh|ktay|ktayomachi|goreng|denhat|hhad|koreno|pho|modern|coc)|omachi|hao ?hao|kokomi|ack mi|ottogi mi|siukay|handyh?|acecook mi\b',
        r'muoi cham|mien|chu$|mi xao tao',
        'Mì gói',
    ),
    (r'mi trung|mi chu$|mi chu xuan', None, 'Mì trứng'),
    (r'hu tieu', None, 'Hủ tiếu'),
    (r'duong phen', None, 'Đường phèn'),
    (r'duong (nau|den)\b', r'tran chau|kem', 'Đường nâu'),
    (r'^(\d+ )?(duong)|duong (tinh|t) luyen|uong tinh luyen', r'thot not', 'Đường'),
    (r'hat nem.*(chay|nam huong|nam)|hat nam knor', r'huong nam', 'Hạt nêm chay'),
    (r'hat nem|h nem|aji ngon', None, 'Hạt nêm'),
    (r'bot canh|bot cah', None, 'Bột canh'),
    (r'bot ngot|bngot|mi chinh|vedan(?! hat)|miwon la', None, 'Bột ngọt'),
    (r'bot nghe|tinh bot nghe', None, 'Bột nghệ'),
    (r'ca ri|cari', None, 'Bột cà ri'),
    (r'ot bot|bot ot', None, 'Ớt bột'),
    (r'^muoi|muaibien|muoibien|muai ?bien|huo?i ?bien|huobien', r'cham|ot|omai|chanh', 'Muối'),
    (r'^(\w+ )*tieu (den|xay|so|trang)', r'swing|banh|lap|hoi|u2', 'Tiêu'),
    (r'\bn(uoc)? ?mam|nmam|^mam (nam|chin|sieu|pet|ong)|chin ?su nuoc mam|cham n ngu|nam ngu', r'cham me', 'Nước mắm'),
    (r'nuoc tuong|ntuong|nt dau|xi dau|n tuong', None, 'Nước tương'),
    (r'dau hao', None, 'Dầu hào'),
    (r'dau me\b', None, 'Dầu mè'),
    (r'dau (an )?(oliu|olive|oliu|sieu n)|oliu', None, 'Dầu olive'),
    (
        r'(^|\s)dau (an|simply|sim|meizan|dnanh|neptune|t luyen|nanh tuong|dau nanh|co\b|cai lan|gao|danh simply|huong duong|tu an|dieu xx)|simply|meizan dau',
        None,
        'Dầu ăn',
    ),
    (r'^dau dieu', None, 'Dầu điều'),
    (r'^dam (gao|tao|trung|xuan)|giam', r'gia', 'Giấm'),
    (r'tuong ot|chin ?su tuong ot|tung ot', None, 'Tương ớt'),
    (r'tuong ca', None, 'Tương cà'),
    (r'mayon|aji ?mayo|aji mayo', r'salad ca', 'Sốt mayonnaise'),
    (r'sa te', r'mi |hao', 'Sa tế'),
    (r'cot dua', r'dau', 'Nước cốt dừa'),
    (r'mam tom', None, 'Mắm tôm'),
    (r'mam nem', None, 'Mắm nêm'),
    (r'mam ruoc', None, 'Mắm ruốc'),
    (r'^chao (mon)', None, 'Chao'),
    (r'mat ong', r'scu|banh|snack|sua', 'Mật ong'),
    (r'^men (no)', None, 'Men nở'),
    (r'baking soda', r'kdr', 'Muối nở'),
    (r'bot (rau cau)|rau cau bot', None, 'Bột rau câu'),
    (r'banh quy|cosy|danisa|oreo|goute|qui bo|banh que xx', r'kem|xop', 'Bánh quy'),
]
R = [(re.compile(a), re.compile(b) if b else None, c) for a, b, c in R]
ID = {x['nameVi']: x['canonicalKey'] for x in json.loads(FILE_MA.read_text(encoding='utf-8'))}
for *_, c in R:
    assert c is None or c in ('BT', '@') or c in ID, c
PRE = re.compile(r'^(\d{6,} |o?0+\d{6,} |[\dt]+ vat ?\d+ |t[123] |\d{6} |vmnk |rc |d\d{8,} )+')


def key(n):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', bd(n))).strip()


def lab(n):
    k = PRE.sub('', key(n))
    if JUNK.search(k):
        return 'junk', None
    if NF.search(k) and not FOODNF.search(k):
        return 'nonfood', None
    for a, b, c in R:
        if c != '@' and a.search(k) and not (b and b.search(k)):
            return 'food', (None if c in (None, 'BT') else ID[c])
    return 'food', None


G = re.compile(
    r'vinmart|vincommerce|winmart|wincommerce|vm\+|bach hoa xanh|bachhoaxanh|co\.?op|minimart|\banan\b|nam oanh|lotte ?mart|big ?c\b|go!|aeon|mega mar|emart|satra|family ?mart|circle ?k|gs ?25|7-eleven|ministop|sieu thi|thuc pham|tap hoa|fresh|food store|cua hang tien|b.s ?mart|bs mart|farm|minh loan|mart\b'
)

# Phiếu trả hàng, không phải mua hàng (soát bằng mắt)
TRA_HANG = {'mcocr_public_145013chgcz'}
KHONG_HANG = re.compile(r'khau trang|bao cao|doanh so|giao dich treo')


def read_receipt(r):
    k = max(range(4), key=lambda k: score(lines(rot(r['ocr'], k, r['width'], r['height']))))
    L = lines(rot(r['ocr'], k, r['width'], r['height']))
    t = bd('\n'.join(L))
    out = {
        'id': r['id'].split(':')[-1],
        'source': r['src'],
        'file': r['src'] + '/' + r['image'],
        'rotate': k,
        'tokens': set(re.findall(r'\w{2,}', t)),
    }
    if not (G.search(t) and not KHONG_HANG.search(t)):
        out['kind'] = 'other'
        out['items'] = []
        return out
    its = []
    for x in items(L) or []:
        n = re.sub(r'\s+', ' ', name(x['line']))
        loai, ma = lab(n)
        if loai == 'junk':
            continue
        q, u, ok = qty(x['line'], x['num'])
        if not u:
            u = next(
                (
                    uu
                    for uu, p in U[1:]
                    if re.search(p, bd(' '.join(re.sub(r'\d{8,}\s*', '', z) for z in x['num'] if len(z) < 60)))
                ),
                None,
            )
        its.append({'name': n, 'quantity': q, 'unit': u, 'type': loai, 'ingredient_id': ma, 'ok': ok})
    # Một dòng không khớp phép tính là cả hóa đơn không đủ tin để dạy model.
    out['kind'] = 'grocery' if its and all(i['ok'] for i in its) else 'unsure'
    out['items'] = its
    return out


def main():
    from add_kaggle_photos import FileQuaMang

    def mo():
        return zipfile.ZipFile(io.BufferedReader(FileQuaMang(KAGGLE), 1 << 20))

    z = mo()
    D = []
    for s in ('mc_ocr', 'uit_mlreceipts'):
        for x in z.read(s + '/annotations.jsonl').decode('utf-8').splitlines():
            r = json.loads(x)
            r['src'] = s
            D.append(read_receipt(r))
    print('Đọc', len(D), 'hóa đơn:', dict(collections.Counter(r['kind'] for r in D)))
    tot = [r for r in D if r['kind'] == 'grocery']
    khac = [r for r in D if r['kind'] == 'other' and len(r['tokens']) > 25]
    random.seed(42)
    tot += random.sample(khac, SO_MAU_TRONG)
    # Cùng một tờ hóa đơn chụp nhiều lần thì phải ở cùng nhóm (để T13 không chia lẫn).
    nhom = list(range(len(tot)))

    def goc(i):
        while nhom[i] != i:
            i = nhom[i]
        return i

    for i in range(len(tot)):
        for j in range(i):
            a, b = tot[i]['tokens'], tot[j]['tokens']
            if len(a & b) > 0.72 * len(a | b):
                nhom[goc(i)] = goc(j)
    ANH.mkdir(parents=True, exist_ok=True)

    def tai(phan):
        z = mo()
        for r in phan:
            p = ANH / (r['id'] + '.jpg')
            if p.exists():
                continue
            im = Image.open(io.BytesIO(z.read(r['file']))).convert('RGB')
            im = im.rotate(90 * r['rotate'], expand=True)
            im.thumbnail((CANH_DAI, CANH_DAI * 2))
            im.save(p, quality=88)

    with ThreadPoolExecutor(8) as t:
        list(t.map(tai, [tot[i::8] for i in range(8)]))
    ten = {}
    with open(OUTPUT / 'receipt_labels.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for i, r in enumerate(tot):
            if r['id'] in TRA_HANG:  # hàng trả lại, không phải hàng đã mua
                continue
            for x in r['items']:
                x.pop('ok')
                ten.setdefault(key(x['name']), x)
            f.write(
                json.dumps(
                    {'id': r['id'], 'source': r['source'], 'group': goc(i), 'kind': r['kind'], 'items': r['items']},
                    ensure_ascii=False,
                )
                + '\n'
            )
    with open(OUTPUT / 'receipt_names.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['raw_name', 'type', 'ingredient_id'])
        for x in ten.values():
            w.writerow([x['name'], x['type'], x['ingredient_id'] or ''])
    tot = [r for r in tot if r['id'] not in TRA_HANG]
    h = [x for r in tot for x in r['items']]
    print('Giữ', len(tot), 'hóa đơn')
    print(
        'Dòng đồ ăn:',
        sum(x['type'] == 'food' for x in h),
        '| có mã:',
        sum(bool(x['ingredient_id']) for x in h),
        '| số mã:',
        len({x['ingredient_id'] for x in h} - {None}),
        '| không phải đồ ăn:',
        sum(x['type'] != 'food' for x in h),
    )
    print('Tên khác nhau:', len(ten))


if __name__ == '__main__':
    main()
