"""T04a - Bước 2: gộp các cách gọi khác nhau của cùng một nguyên liệu.

Chạy từ thư mục smart-kitchen:  python data/ingredients/merge_ingredient_names.py
Kết quả: data/ingredients/merged_ingredient_names.csv (300 tên hay gặp nhất sau khi gộp)

Muốn sửa kết quả thì sửa BỐN bảng quy tắc dưới đây rồi chạy lại.
"""
import re
from collections import defaultdict

import pandas as pd

from count_ingredient_names import THU_MUC, doc_cac_mon

# Quy tắc 1: bỏ chữ chỉ cách sơ chế ở cuối tên. "tỏi băm" -> "tỏi"
SO_CHE = ["băm nhỏ", "băm nhuyễn", "băm", "cắt sợi", "cắt nhỏ", "cắt khúc", "cắt lát",
          "thái lát", "thái sợi", "đập dập", "bào mỏng", "bào sợi"]

# Quy tắc 2: tên bắt đầu bằng các chữ này thì bỏ phần hiệu phía sau.
# "nước tương phú sĩ" -> "nước tương"
BO_HIEU = ["bột ngọt", "hạt nêm chay", "hạt nêm", "nước tương", "giấm gạo"]

# Quy tắc 3: hai tên, một nguyên liệu. Bên trái đổi thành bên phải.
GOP = {
    # gia vị
    "đường trắng": "đường", "đường cát": "đường", "đường cát trắng": "đường", "đường vàng": "đường",
    "muối hột": "muối", "tiêu xay": "tiêu", "hạt tiêu": "tiêu", "tiêu sọ": "tiêu",
    "giấm gạo": "giấm", "xì dầu": "nước tương", "sa tế tôm": "sa tế", "ớt sa tế": "sa tế",
    "dầu màu điều": "dầu điều", "màu dầu điều": "dầu điều", "dầu oliu": "dầu olive",
    "bột ớt": "ớt bột", "bột ngũ vị hương": "ngũ vị hương", "tinh chất vani": "vani",
    "thanh quế": "quế", "bột quế": "quế", "dầu hào maggi": "dầu hào", "dầu hào chay": "dầu hào",
    "hành tím phi": "hành phi", "bột xù": "bột chiên xù", "cơm mẻ": "mẻ",
    # rau thơm, củ gia vị
    "ớt sừng": "ớt", "ớt hiểm": "ớt", "ớt hiểm đỏ": "ớt", "ớt hiểm xanh": "ớt", "ớt xanh": "ớt",
    "ớt xiêm": "ớt", "ớt xiêm xanh": "ớt", "ớt sợi": "ớt", "ớt bằm": "ớt",
    "tỏi tép": "tỏi", "tỏi xay": "tỏi", "tỏi bằm": "tỏi", "tỏi củ": "tỏi",
    "hành tím củ": "hành tím", "hành khô": "hành tím", "hành tím bào": "hành tím",
    "đầu hành lá": "hành lá", "đầu hành": "hành lá", "hành tây tím": "hành tây",
    "hành boa rô": "boa rô", "hành boaro": "boa rô", "boaro": "boa rô", "boa-rô": "boa rô",
    "sả cây": "sả", "gừng non": "gừng", "gừng sợi": "gừng", "gừng lát": "gừng",
    "củ riềng": "riềng", "nghệ tươi": "nghệ", "củ nghệ": "nghệ",
    "ngò om": "rau om", "rau mùi": "ngò rí", "cọng ngò rí": "ngò rí", "ngò": "ngò rí",
    "húng lũi": "húng lủi", "rau húng lủi": "húng lủi", "lá húng lủi": "húng lủi",
    "rau quế": "húng quế", "lá húng quế": "húng quế", "lá tía tô": "tía tô",
    # rau củ, nấm
    "cà chua bi": "cà chua", "cà chua chín": "cà chua", "cà chua chín đỏ": "cà chua",
    "bắp mỹ": "bắp", "bắp hột": "bắp", "bắp nếp": "bắp", "giá": "giá đỗ", "giá sống": "giá đỗ",
    "ớt chuông đỏ": "ớt chuông", "ớt chuông xanh": "ớt chuông", "ớt chuông vàng": "ớt chuông",
    "bắp cải trắng": "bắp cải", "rau xà lách": "xà lách", "tần ô": "rau tần ô", "cần nước": "rau cần nước",
    "mướp hương": "mướp", "hẹ lá": "hẹ", "bắp chuối bào": "bắp chuối", "hoa chuối bào": "bắp chuối",
    "rau muống bào": "rau muống", "rau muống cọng": "rau muống", "đậu hà lan trái": "đậu hà lan",
    "nấm đông cô": "nấm hương", "nấm đông cô tươi": "nấm hương", "nấm đông cô khô": "nấm hương",
    "nấm hương khô": "nấm hương", "nấm rơm búp": "nấm rơm", "mộc nhĩ": "nấm mèo", "lá bạc hà": "bạc hà",
    # thịt, trứng, sữa, hải sản
    "thịt ba rọi": "thịt ba chỉ", "thịt heo bằm": "thịt heo xay", "thịt heo băm": "thịt heo xay",
    "thịt xay": "thịt heo xay", "thịt băm": "thịt heo xay", "thịt nạc dăm xay": "thịt heo xay",
    "thịt bò bằm": "thịt bò xay", "thịt bò băm": "thịt bò xay", "thịt bò phi lê": "thịt bò",
    "bắp bò hoa": "bắp bò", "xương ống": "xương heo", "thịt chân giò heo": "giò heo", "móng giò heo": "giò heo",
    "ba rọi xông khói": "thịt xông khói", "thịt ba rọi xông khói": "thịt xông khói",
    "gà": "thịt gà", "gà ta": "thịt gà", "thịt ức gà": "ức gà", "vịt": "thịt vịt",
    "trứng": "trứng gà", "trứng gà ta": "trứng gà", "lòng đỏ trứng gà": "trứng gà",
    "lòng trắng trứng gà": "trứng gà", "trứng muối": "trứng vịt muối", "lòng đỏ trứng muối": "trứng vịt muối",
    "bơ": "bơ lạt", "sữa tươi không đường": "sữa tươi", "sữa tươi có đường": "sữa tươi",
    "sữa đặc có đường": "sữa đặc", "whipping cream": "kem whipping", "phô mai con bò cười": "phô mai",
    "phô mai lát": "phô mai", "phô mai mozzarella": "phô mai",
    "tôm tươi": "tôm", "tôm sú": "tôm", "tôm sú tươi": "tôm", "tôm thẻ": "tôm", "tôm đất": "tôm",
    "mực ống": "mực", "mực lá": "mực", "mực tươi": "mực", "cá hồi phi lê": "cá hồi",
    # trái cây
    "trái tắc": "tắc", "thơm chín": "thơm", "xoài chín": "xoài", "xoài keo": "xoài", "cam vàng": "cam",
    "chanh vàng": "chanh", "khế chua": "khế", "táo đỏ": "táo", "me chín": "me", "me chua": "me",
    "nước dừa": "nước dừa tươi", "dừa xiêm": "nước dừa tươi",
    # làm bánh
    "kem sữa tươi": "kem whipping", "bột rau câu dẻo": "bột rau câu", "bột rau câu giòn": "bột rau câu",
    "lá gelatine": "gelatine", "bột gelatine": "gelatine", "bột matcha": "bột trà xanh",
    "cream cheese": "kem phô mai",
    # đậu, hạt, tinh bột
    "đậu phộng rang": "đậu phộng", "mè trắng": "mè", "mè trắng rang": "mè", "mè rang": "mè", "mè đen": "mè",
    "đậu xanh không vỏ": "đậu xanh", "đậu xanh cà vỏ": "đậu xanh", "hạt sen tươi": "hạt sen",
    "hạt sen khô": "hạt sen", "đậu hũ trắng": "đậu hũ", "đậu hủ chiên": "đậu hũ chiên",
    "gạo tẻ": "gạo", "bún tươi": "bún", "bún khô": "bún", "bún tàu": "miến",
    "bánh mì sandwich": "bánh mì", "cơm trắng": "cơm", "cơm nguội": "cơm", "mì tôm": "mì gói",
}

# Quy tắc 4: không phải một nguyên liệu cụ thể thì bỏ.
BO_QUA = {"gia vị", "ăn kèm", "trang trí", "n/a", "nước", "nước lọc"}


def ten_chuan(ten):
    ten = ten.replace('"', "").replace("®", "").strip()
    if not ten.startswith("thịt"):  # thịt xay bán riêng nên không bỏ chữ "băm" của thịt
        for chu in SO_CHE:
            ten = re.sub(rf"\s+{chu}$", "", ten)
    for dau in BO_HIEU:
        if ten.startswith(dau):
            ten = dau
            break
    ten = GOP.get(ten, ten)
    return None if ten in BO_QUA else ten


if __name__ == "__main__":
    so_mon = defaultdict(int)
    cach_goi = defaultdict(set)
    for mon in doc_cac_mon():
        da_co = set()  # một món có cả "tỏi" và "tỏi băm" thì chỉ tính một lần
        for goc in mon:
            chuan = ten_chuan(goc)
            if chuan:
                da_co.add(chuan)
                cach_goi[chuan].add(goc)
        for chuan in da_co:
            so_mon[chuan] += 1

    bang = pd.DataFrame(
        [(t, n, " | ".join(sorted(cach_goi[t] - {t}))) for t, n in so_mon.items()],
        columns=["ten_chuan", "so_mon", "gop_tu"],
    ).sort_values(["so_mon", "ten_chuan"], ascending=[False, True])
    bang.head(300).to_csv(THU_MUC / "merged_ingredient_names.csv", index=False, encoding="utf-8-sig")
    print(len(bang), "tên sau khi gộp")
    print(bang.head(40)[["ten_chuan", "so_mon"]].to_string(index=False))
