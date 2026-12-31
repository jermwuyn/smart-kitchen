"""T04a - Bước 2: danh sách nguyên liệu được chọn, xếp theo nhóm.

Chạy từ thư mục smart-kitchen:  python data/ingredients/select_ingredients.py
Kết quả: data/ingredients/selected_ingredients.csv

Muốn thêm hoặc bớt nguyên liệu thì sửa bảng NHOM rồi chạy lại.
"""
from collections import Counter

import pandas as pd

from count_ingredient_names import THU_MUC, doc_cac_mon
from merge_ingredient_names import ten_chuan

NHOM = {
    "Thịt": """thịt heo, thịt ba chỉ, thịt heo xay, thịt nạc dăm, sườn non, sườn heo, xương heo, giò heo,
        tai heo, gan heo, mỡ heo, thịt bò, bắp bò, thịt bò xay, thịt gà, ức gà, cánh gà, đùi gà,
        chân gà, thịt vịt, thịt ếch, da heo""",
    "Đồ chế biến sẵn": "giò sống, chả lụa, xúc xích, lạp xưởng, thịt nguội, thịt xông khói, chà bông, chả cá, kim chi, chả lụa chay",
    "Trứng, sữa": "trứng gà, trứng vịt, trứng cút, trứng vịt muối, sữa tươi, sữa đặc, sữa chua, phô mai, bơ lạt, kem whipping",
    "Hải sản": """tôm, tôm khô, mực, nghêu, cua biển, cua đồng, ốc bươu, bạch tuộc, lươn, cá lóc, cá hồi,
        cá diêu hồng, cá thác lác, cá nục, cá thu, cá ngừ, cá rô, cá trắm, cá chép, cá basa, thịt cua""",
    "Rau củ": """cà rốt, khoai tây, khoai lang, khoai môn, khoai mì, củ cải trắng, củ dền, củ sắn, củ năng, củ sen,
        su hào, su su, cà chua, dưa leo, bí đỏ, bí đao, bí ngòi, bầu, mướp, khổ qua, cà tím, đậu bắp, đậu que,
        đậu đũa, đậu hà lan, bắp, bắp non, ớt chuông, bắp cải, bắp cải tím, cải thảo, cải thìa, cải ngọt,
        cải bẹ xanh, cải bó xôi, bông cải xanh, bông cải trắng, rau muống, rau mồng tơi, rau dền, rau ngót,
        rau tần ô, xà lách, xà lách xoong, giá đỗ, măng tươi, măng chua, măng tây, bắp chuối, bạc hà,
        cần tây, cần tàu, hẹ, hành tây, dưa cải chua, bông hẹ, rau mầm""",
    "Nấm": "nấm rơm, nấm hương, nấm mèo, nấm kim châm, nấm đùi gà, nấm bào ngư, nấm mỡ",
    "Rau thơm, củ gia vị": """hành lá, hành tím, boa rô, tỏi, gừng, riềng, nghệ, sả, ớt, ngò rí, ngò gai, rau om, rau răm,
        húng quế, húng lủi, tía tô, thì là, lá lốt, lá chanh, lá dứa,
        ngò tây, tiêu xanh, lá chuối""",
    "Trái cây": """chanh, tắc, thơm, khế, me, chuối, táo, cam, xoài, xoài xanh, dâu tây, đu đủ, dưa hấu, nho,
        trái bơ, nước dừa tươi, chanh dây, kiwi, sầu riêng, dừa tươi""",
    "Đậu, hạt": """đậu hũ, đậu hũ non, đậu hũ chiên, tàu hũ ky, đậu phộng, đậu xanh, đậu đỏ, đậu đen, mè,
        hạt sen, hạt điều, hạnh nhân, bơ đậu phộng""",
    "Gạo, bột, bún mì": """gạo, gạo nếp, cơm, bột gạo, bột nếp, bột mì, bột năng, bột bắp, bột chiên giòn, bột chiên xù,
        bún, miến, bánh phở, bánh tráng, bánh mì, mì trứng, mì gói, mì ý, nui, hủ tiếu""",
    "Gia vị, nước chấm": """đường, đường phèn, muối, tiêu, hạt nêm, hạt nêm chay, bột ngọt, bột canh, nước mắm,
        nước tương, dầu hào, dầu ăn, dầu mè, dầu điều, dầu olive, giấm, tương ớt, tương cà, sốt mayonnaise, sa tế,
        ớt bột, bột nghệ, bột cà ri, ngũ vị hương, hoa hồi, quế, nước cốt chanh, nước cốt dừa, nước cốt me,
        nước màu, mắm tôm, mắm nêm, mắm ruốc, chao, mật ong, rượu trắng, hành phi, bột nở, men nở,
        nước mắm chay, đường thốt nốt, rượu vang, nước dùng, nước dùng gà, nước đường, nước lá dứa""",
    "Làm bánh": """vani, đường bột, đường nâu, dừa nạo, bột cacao, chocolate đen, muối nở, kem phô mai,
        bột rau câu, gelatine, bột trà xanh, bột báng, bánh quy""",
}

if __name__ == "__main__":
    dem = Counter()
    for mon in doc_cac_mon():
        dem.update({ten_chuan(t) for t in mon} - {None})

    dong = [(" ".join(t.split()), nhom, dem[" ".join(t.split())])
            for nhom, ds in NHOM.items() for t in ds.split(",")]
    bang = pd.DataFrame(dong, columns=["ten_chuan", "nhom", "so_mon"])
    trung = bang[bang.ten_chuan.duplicated()].ten_chuan.tolist()
    if trung:
        raise SystemExit(f"Bị trùng, hãy xoá bớt: {trung}")
    bang.to_csv(THU_MUC / "selected_ingredients.csv", index=False, encoding="utf-8-sig")

    print(len(bang), "nguyên liệu được chọn")
    print("Ít gặp trong DS300 (dưới 5 món):", ", ".join(bang[bang.so_mon < 5].ten_chuan) or "không có")
    da_chon = set(bang.ten_chuan)
    print("\n40 tên hay gặp nhất CHƯA được chọn:")
    con_lai = [(t, n) for t, n in dem.most_common() if t not in da_chon][:40]
    print(", ".join(f"{t} ({n})" for t, n in con_lai))
