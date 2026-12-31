"""Từ điển nguyên liệu đầy đủ cho ứng dụng (phần T04b mà các model AI cần dùng).

Lấy 262 mã trong ingredient_ids.json rồi thêm: tên tiếng Anh, tên gọi khác (có cả tiếng Bắc),
đơn vị, quy đổi đơn vị, chỗ cất và số ngày bảo quản. File ingredient_ids.json không bị sửa.

Chạy ở thư mục gốc của repo:  python data/ingredients/build_master_ingredients.py
Kết quả: data/ingredients/master_ingredients.json (đúng các trường ở mục master_ingredients của SRS)

Số ngày bảo quản là ước lượng cho hàng còn tươi hoặc chưa mở nắp, chỉ dùng để gợi ý hạn dùng;
người dùng luôn sửa được trước khi lưu.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
THU_MUC = Path(__file__).resolve().parent

# nhóm: (đơn vị, chỗ cất, ngày ngăn mát, ngày ngăn đông, ngày để ngoài). None = không nên cất ở đó.
MAC_DINH = {
    "Thịt": ("g", "FREEZER", 2, 120, None),
    "Đồ chế biến sẵn": ("g", "FRIDGE", 14, 60, None),
    "Trứng, sữa": ("quả", "FRIDGE", 30, None, None),
    "Hải sản": ("g", "FREEZER", 1, 90, None),
    "Rau củ": ("g", "FRIDGE", 5, None, 2),
    "Nấm": ("g", "FRIDGE", 5, None, 1),
    "Rau thơm, củ gia vị": ("g", "FRIDGE", 5, None, 2),
    "Trái cây": ("quả", "FRIDGE", 10, None, 4),
    "Đậu, hạt": ("g", "PANTRY", None, None, 180),
    "Gạo, bột, bún mì": ("g", "PANTRY", None, None, 180),
    "Gia vị, nước chấm": ("g", "PANTRY", None, None, 365),
    "Làm bánh": ("g", "PANTRY", None, None, 365),
}
GIA_VI_NEN = set("""duong muoi tieu hat_nem bot_ngot bot_canh nuoc_mam nuoc_tuong dau_an toi
hanh_tim giam tuong_ot""".split())  # luôn coi như có sẵn trong bếp

# mã | tên tiếng Anh | tên gọi khác | đơn vị,chỗ cất,mát,đông,ngoài (bỏ trống = theo nhóm)
BANG = """
thit_heo|pork|thịt lợn,lợn,heo,thịt nạc heo,nạc thăn,thăn lợn,thịt mông,thịt đùi heo,thịt nạc|
thit_ba_chi|pork belly|ba rọi,thịt ba rọi,ba chỉ,ba chỉ heo,ba chỉ lợn,ba chỉ rút sườn|
thit_heo_xay|minced pork|thịt lợn xay,thịt băm,thịt nạc xay,thịt heo băm,thịt xay|
thit_nac_dam|pork shoulder|nạc dăm,nạc vai,thịt nạc vai,thịt vai heo,nạc vai lợn|
suon_non|pork cartilage ribs|sụn non,sườn sụn,sườn non heo,sườn non lợn|
suon_heo|pork ribs|sườn lợn,sườn già,sườn cốt lết,sườn,cốt lết,sườn vai|
xuong_heo|pork bones|xương lợn,xương ống,xương đuôi,xương cục,xương hầm|
gio_heo|pork hock|chân giò,giò lợn,móng giò,chân giò heo,bắp giò|
tai_heo|pig ear|tai lợn,lỗ tai heo|
gan_heo|pork liver|gan lợn|
mo_heo|pork fat|mỡ lợn,mỡ khổ|
thit_bo|beef|bò,thăn bò,thịt bò thăn,bò phi lê,thịt đùi bò,ba chỉ bò,bò cuộn,nạm bò,gầu bò|
bap_bo|beef shank|bắp hoa bò,thịt bắp bò,bắp bò hoa|
thit_bo_xay|minced beef|bò băm,bò xay,thịt bò băm|
thit_ga|chicken|gà,gà ta,gà công nghiệp,gà nguyên con,gà ri,phi lê gà|
uc_ga|chicken breast|lườn gà,ức gà phi lê,thịt ức gà|
canh_ga|chicken wings|cánh tỏi gà,cánh gà giữa,âu cánh gà|
dui_ga|chicken thighs|đùi tỏi gà,má đùi gà,đùi gà góc tư,tỏi gà,đùi gà ta|
chan_ga|chicken feet|chân gà rút xương,chưn gà|
thit_vit|duck|vịt,vịt nguyên con,ức vịt,đùi vịt|
thit_ech|frog|ếch,đùi ếch,ếch đồng|
da_heo|pork skin|bì lợn,bì heo,da lợn|
gio_song|raw pork paste|mọc,giò sống heo,thịt quết,mọc tươi|g,FRIDGE,3,60,
cha_lua|vietnamese pork roll|giò lụa,giò,chả,chả quế|g,FRIDGE,7,60,
xuc_xich|sausage|xúc xích đức,xúc xích heo,xúc xích tiệt trùng|cây,FRIDGE,30,90,
lap_xuong|chinese sausage|lạp sườn,lạp xường,lạp xưởng|g,FRIDGE,30,120,
thit_nguoi|ham|giăm bông,jambon,dăm bông,ham|g,FRIDGE,10,60,
thit_xong_khoi|bacon|ba chỉ xông khói,ba rọi xông khói,thịt hun khói,bacon|g,FRIDGE,14,60,
cha_bong|pork floss|ruốc,ruốc thịt,ruốc heo,ruốc lợn,chà bông heo|g,PANTRY,60,,30
cha_ca|fish cake|chả cá chiên,cá viên,chả cá thu|g,FREEZER,5,90,
kim_chi|kimchi|kim chi cải thảo,cải thảo muối cay|g,FRIDGE,60,,
cha_lua_chay|vegan ham|giò lụa chay,giò chay,chả chay|g,FRIDGE,14,60,
trung_ga|eggs|trứng,hột gà,trứng gà ta|quả,FRIDGE,30,,10
trung_vit|duck eggs|hột vịt,trứng vịt lạt|quả,FRIDGE,30,,10
trung_cut|quail eggs|trứng chim cút,hột cút|quả,FRIDGE,25,,7
trung_vit_muoi|salted duck eggs|trứng muối,hột vịt muối,lòng đỏ trứng muối|quả,FRIDGE,60,,30
sua_tuoi|milk|sữa bò,sữa tươi không đường,sữa tươi tiệt trùng,sữa thanh trùng,sữa nước|ml,FRIDGE,7,,120
sua_dac|condensed milk|sữa ông thọ,sữa đặc có đường,sữa đặc ông thọ,sữa ngôi sao|g,PANTRY,60,,300
sua_chua|yogurt|da ua,ya ua,sữa chua không đường,sữa chua ăn|hộp,FRIDGE,30,,
pho_mai|cheese|phô mát,pho mát,phô mai mozzarella,cheese,phô mai lát|g,FRIDGE,30,90,
bo_lat|butter|bơ,bơ nhạt,bơ động vật,bơ mặn,bơ lạt anchor|g,FRIDGE,90,270,
kem_whipping|whipping cream|kem tươi,whipping cream,kem sữa tươi,topping cream|ml,FRIDGE,14,,
tom|shrimp|tôm sú,tôm thẻ,tôm tươi,tôm đất,tôm càng,tép tươi|
tom_kho|dried shrimp|tép khô,tôm nõn khô,tôm nõn|g,FRIDGE,120,365,60
muc|squid|mực ống,mực lá,mực tươi,mực nang,mực trứng|
ngheu|clams|ngao,nghêu,thịt ngao,ngao trắng|g,FRIDGE,1,60,
cua_bien|crab|cua,cua gạch,cua thịt,ghẹ|
cua_dong|freshwater crab|cua đồng xay,rạm|
oc_buou|apple snails|ốc,ốc nhồi,ốc bươu|g,FRIDGE,2,60,
bach_tuoc|octopus|bạch tuộc,bạch tuộc nhỏ|
luon|eel|lươn đồng,thịt lươn|
ca_loc|snakehead fish|cá quả,cá chuối,cá tràu|
ca_hoi|salmon|cá hồi phi lê,salmon,cá hồi na uy|
ca_dieu_hong|red tilapia|cá điêu hồng,cá rô phi đỏ|
ca_thac_lac|clown knifefish|cá thát lát|
ca_nuc|scad|cá nục,cá nục suôn|
ca_thu|mackerel|cá thu cắt khúc,cá thu phấn|
ca_ngu|tuna|cá ngừ đại dương,cá ngừ tươi,cá ngừ hộp|
ca_ro|climbing perch|cá rô đồng,cá rô|
ca_tram|grass carp|cá trắm cỏ,cá trắm đen|
ca_chep|carp|cá gáy,cá chép giòn|
ca_basa|basa fish|cá ba sa,phi lê cá basa,cá tra,cá tra phi lê|
thit_cua|crab meat|thịt ghẹ,thịt càng cua,nạc cua|
ca_rot|carrot|cà-rốt,củ cà rốt|củ,FRIDGE,21,,5
khoai_tay|potato|củ khoai tây,khoai tây đà lạt|củ,PANTRY,30,,21
khoai_lang|sweet potato|khoai lang mật,khoai lang nhật,khoai lang tím|củ,PANTRY,,,14
khoai_mon|taro|khoai sọ|củ,PANTRY,14,,14
khoai_mi|cassava|sắn,củ mì,sắn tươi|g,PANTRY,7,,4
cu_cai_trang|daikon radish|củ cải,củ cải trắng,cải củ|củ,FRIDGE,14,,4
cu_den|beetroot|củ dền đỏ,củ dền|củ,FRIDGE,21,,7
cu_san|jicama|củ đậu,sắn nước,củ sắn nước|củ,FRIDGE,14,,7
cu_nang|water chestnut|mã thầy,củ mã thầy|g,FRIDGE,10,,4
cu_sen|lotus root|củ sen tươi|g,FRIDGE,7,,3
su_hao|kohlrabi|củ su hào|củ,FRIDGE,14,,4
su_su|chayote|quả su su,trái su su|quả,FRIDGE,14,,5
ca_chua|tomato|cà,cà tomat,cà chua bi,cà chua cherry|quả,FRIDGE,10,,5
dua_leo|cucumber|dưa chuột,dưa chuột baby|quả,FRIDGE,7,,3
bi_do|pumpkin|bí ngô,bí đỏ hồ lô,bí rợ|g,FRIDGE,14,,21
bi_dao|winter melon|bí xanh,bí phấn|g,FRIDGE,10,,10
bi_ngoi|zucchini|bí ngòi xanh,zucchini,bí ngồi|quả,FRIDGE,7,,3
bau|bottle gourd|quả bầu,trái bầu,bầu sao|quả,FRIDGE,7,,4
muop|luffa|mướp hương,quả mướp,trái mướp|quả,FRIDGE,5,,2
kho_qua|bitter melon|mướp đắng,khổ qua rừng|quả,FRIDGE,6,,3
ca_tim|eggplant|cà dái dê,cà tím dài|quả,FRIDGE,7,,3
dau_bap|okra|mướp tây|g,FRIDGE,5,,2
dau_que|green beans|đậu cô ve,đỗ cove,đậu cove,đậu ve,đỗ quả|g,FRIDGE,6,,2
dau_dua|yardlong beans|đỗ đũa,đậu đũa|g,FRIDGE,5,,2
dau_ha_lan|green peas|đậu hòa lan,đậu hà lan hạt,đỗ hà lan|g,FRIDGE,5,240,2
bap|corn|ngô,ngô ngọt,bắp mỹ,ngô nếp,bắp ngô,trái bắp,hạt ngô|quả,FRIDGE,5,,2
bap_non|baby corn|ngô non,ngô bao tử|g,FRIDGE,5,,2
ot_chuong|bell pepper|ớt ngọt,ớt Đà Lạt,ớt chuông đỏ,ớt chuông vàng|quả,FRIDGE,10,,4
bap_cai|cabbage|cải bắp,bắp sú,bắp cải trắng,bắp cải trái tim|g,FRIDGE,21,,5
bap_cai_tim|red cabbage|cải bắp tím,bắp sú tím|g,FRIDGE,21,,5
cai_thao|napa cabbage|cải bao,cải thảo,cải cuốn|g,FRIDGE,14,,3
cai_thia|bok choy|cải chíp,cải chip,cải bẹ trắng|g,FRIDGE,5,,1
cai_ngot|choy sum|cải ngồng,rau cải ngọt|g,FRIDGE,4,,1
cai_be_xanh|mustard greens|cải xanh,cải canh,cải cay,rau cải|g,FRIDGE,4,,1
cai_bo_xoi|spinach|rau chân vịt,rau bina,bó xôi|g,FRIDGE,4,,1
bong_cai_xanh|broccoli|súp lơ xanh,xúp lơ xanh,cải bông xanh,broccoli|g,FRIDGE,7,,2
bong_cai_trang|cauliflower|súp lơ trắng,hoa lơ,súp lơ,cải bông trắng|g,FRIDGE,7,,2
rau_muong|water spinach|rau muống nước,rau muống hạt,muống|g,FRIDGE,3,,1
rau_mong_toi|malabar spinach|mồng tơi,mùng tơi,rau mùng tơi|g,FRIDGE,3,,1
rau_den|amaranth greens|dền đỏ,rau dền đỏ,dền cơm|g,FRIDGE,3,,1
rau_ngot|katuk leaves|bồ ngót,rau bồ ngót,rau bù ngót|g,FRIDGE,3,,1
rau_tan_o|chrysanthemum greens|cải cúc,rau cải cúc,tần ô|g,FRIDGE,3,,1
xa_lach|lettuce|rau xà lách,xà lách lolo,rau diếp,xà lách búp mỡ|g,FRIDGE,5,,1
xa_lach_xoong|watercress|cải xoong,rau cải xoong,xà lách son|g,FRIDGE,3,,1
gia_do|bean sprouts|giá,giá đậu xanh,giá sống|g,FRIDGE,3,,1
mang_tuoi|fresh bamboo shoots|măng,măng củ,măng lá,măng nứa|g,FRIDGE,7,,2
mang_chua|sour bamboo shoots|măng ngâm chua,măng chua thái lát|g,FRIDGE,30,,
mang_tay|asparagus|măng tây xanh|g,FRIDGE,5,,1
bap_chuoi|banana blossom|hoa chuối,nõn chuối,bắp chuối bào|g,FRIDGE,5,,2
bac_ha|taro stem|dọc mùng,rọc mùng,môn bạc hà|g,FRIDGE,4,,2
can_tay|celery|rau cần tây,cần tây|g,FRIDGE,10,,2
can_tau|chinese celery|cần ta,rau cần,cần nước,rau cần ta|g,FRIDGE,4,,1
he|garlic chives|lá hẹ,rau hẹ|g,FRIDGE,4,,1
hanh_tay|onion|củ hành tây,hành tây tím|củ,PANTRY,30,,30
dua_cai_chua|pickled mustard greens|dưa chua,dưa muối,cải chua,dưa cải|g,FRIDGE,30,,
bong_he|chive flowers|hoa hẹ,bông hẹ|g,FRIDGE,4,,1
rau_mam|sprouts|mầm cải,rau mầm cải|g,FRIDGE,3,,1
nam_rom|straw mushroom|nấm rạ|
nam_huong|shiitake mushroom|nấm đông cô,đông cô,nấm hương khô|g,PANTRY,7,,180
nam_meo|wood ear mushroom|mộc nhĩ,nấm mộc nhĩ,nấm tai mèo|g,PANTRY,7,,300
nam_kim_cham|enoki mushroom|kim châm|g,FRIDGE,7,,1
nam_dui_ga|king oyster mushroom|nấm đùi gà baby|g,FRIDGE,10,,1
nam_bao_ngu|oyster mushroom|nấm sò,nấm bào ngư xám|
nam_mo|button mushroom|nấm mỡ trắng,nấm mỡ nâu,nấm champignon|g,FRIDGE,6,,1
hanh_la|green onion|hành hoa,hành xanh,hành lá xắt nhỏ,cọng hành|g,FRIDGE,6,,2
hanh_tim|shallot|hành củ,hành khô,hành ta,củ hành tím,hành đỏ|g,PANTRY,,,45
boa_ro|leek|tỏi tây,hành boa rô,hành ba rô,hành baro|g,FRIDGE,10,,2
toi|garlic|tỏi ta,củ tỏi,tỏi băm,tép tỏi,tỏi khô|g,PANTRY,,,60
gung|ginger|củ gừng,gừng tươi,gừng già,gừng lát|g,FRIDGE,30,,14
rieng|galangal|củ riềng,riềng xay|g,FRIDGE,21,,10
nghe|turmeric root|củ nghệ,nghệ tươi,nghệ vàng|g,FRIDGE,30,,14
sa|lemongrass|sả cây,củ sả,sả băm,cây sả|g,FRIDGE,14,,5
ot|chili|ớt tươi,ớt hiểm,ớt sừng,ớt chỉ thiên,ớt xiêm,ớt đỏ,ớt khô|g,FRIDGE,10,,4
ngo_ri|cilantro|rau mùi,mùi ta,ngò,rau ngò,rau mùi ta|g,FRIDGE,5,,1
ngo_gai|sawtooth coriander|mùi tàu,ngò tàu|g,FRIDGE,5,,1
rau_om|rice paddy herb|ngổ,rau ngổ,ngò om,ngổ om|g,FRIDGE,4,,1
rau_ram|vietnamese coriander|răm|g,FRIDGE,5,,1
hung_que|thai basil|rau quế,húng chó,quế lá,rau húng quế|g,FRIDGE,4,,1
hung_lui|mint|bạc hà lá,rau húng,húng láng,rau bạc hà|g,FRIDGE,4,,1
tia_to|perilla|lá tía tô,rau tía tô|g,FRIDGE,4,,1
thi_la|dill|thìa là,rau thì là|g,FRIDGE,4,,1
la_lot|wild betel leaf|lá lốp,rau lá lốt|g,FRIDGE,4,,1
la_chanh|lime leaves|lá chanh thái,lá chanh tươi|g,FRIDGE,14,,3
la_dua|pandan leaves|lá nếp,lá dứa thơm|g,FRIDGE,10,,4
ngo_tay|parsley|mùi tây,rau mùi tây,parsley|g,FRIDGE,6,,1
tieu_xanh|green peppercorn|hạt tiêu xanh,tiêu tươi|g,FRIDGE,14,,5
la_chuoi|banana leaf|lá chuối tươi|lá,FRIDGE,10,,3
chanh|lime|chanh tươi,chanh không hạt,chanh ta,chanh vàng,quả chanh|quả,FRIDGE,21,,7
tac|calamansi|quất,trái tắc,quả quất,trái quất|g,FRIDGE,14,,5
thom|pineapple|dứa,trái thơm,khóm,quả dứa|quả,FRIDGE,5,,3
khe|star fruit|khế chua,khế ngọt|quả,FRIDGE,7,,3
me_chua|tamarind|me,me vắt,me chín,trái me|g,PANTRY,180,,120
chuoi|banana|chuối già,chuối tiêu,chuối cau,chuối sứ,chuối tây|quả,PANTRY,,,5
tao|apple|táo đỏ,táo xanh,bom,trái bom,táo fuji|quả,FRIDGE,30,,7
cam|orange|cam sành,cam vàng,quả cam,cam xoàn|quả,FRIDGE,21,,7
xoai|mango|xoài chín,xoài cát|quả,FRIDGE,6,,4
xoai_xanh|green mango|xoài sống,xoài keo|quả,FRIDGE,12,,6
dau_tay|strawberry|dâu,dâu tây đà lạt|g,FRIDGE,4,180,1
du_du|papaya|đu đủ chín,đu đủ xanh|quả,FRIDGE,6,,4
dua_hau|watermelon|dưa đỏ,dưa hấu không hạt|quả,FRIDGE,7,,10
nho|grapes|nho đỏ,nho xanh,nho đen|g,FRIDGE,10,,2
trai_bo|avocado|quả bơ,bơ trái,bơ sáp,bơ 034|quả,FRIDGE,5,,4
nuoc_dua_tuoi|coconut water|nước dừa,nước dừa xiêm|ml,FRIDGE,3,,180
chanh_day|passion fruit|chanh leo,chanh dây tím|quả,FRIDGE,14,,6
kiwi|kiwi|trái kiwi,kiwi vàng,kiwi xanh|quả,FRIDGE,21,,5
sau_rieng|durian|cơm sầu riêng,múi sầu riêng|g,FRIDGE,4,120,2
dua_tuoi|coconut|trái dừa,cùi dừa,cơm dừa,dừa|quả,FRIDGE,10,,7
dau_hu|tofu|đậu phụ,tàu hũ,đậu khuôn,đậu hủ|g,FRIDGE,4,,
dau_hu_non|soft tofu|đậu phụ non,tàu hũ non,đậu hủ non|g,FRIDGE,10,,
dau_hu_chien|fried tofu|đậu phụ rán,đậu rán,tàu hũ chiên,đậu hủ chiên|g,FRIDGE,5,60,
tau_hu_ky|tofu skin|váng đậu,phù trúc,phù chúc,tàu hủ ky|g,PANTRY,10,,180
dau_phong|peanuts|lạc,đậu phộng rang,lạc rang,đậu phụng|
dau_xanh|mung beans|đỗ xanh,đậu xanh cà vỏ,đậu xanh không vỏ|
dau_do|red beans|đỗ đỏ,đậu đỏ hạt|
dau_den|black beans|đỗ đen,đậu đen xanh lòng|
hat_me|sesame seeds|mè,vừng,mè trắng,mè đen,vừng rang,mè rang|
hat_sen|lotus seeds|sen hạt,hột sen,hạt sen tươi|g,PANTRY,5,120,180
hat_dieu|cashews|điều,nhân điều,đào lộn hột|
hanh_nhan|almonds|hạt hạnh nhân,hạnh nhân lát|
bo_dau_phong|peanut butter|bơ lạc,bơ đậu phụng|g,PANTRY,,,180
gao|rice|gạo tẻ,gạo st25,gạo thơm,gạo lứt,gạo tám|g,PANTRY,,,180
gao_nep|sticky rice|nếp,gạo nếp cái hoa vàng,nếp than|
com|cooked rice|cơm nguội,cơm trắng|chén,FRIDGE,3,30,
bot_gao|rice flour|bột gạo tẻ|
bot_nep|glutinous rice flour|bột gạo nếp|
bot_mi|wheat flour|bột mì đa dụng,bột mì số 13,bột mì số 8,bột mỳ|
bot_nang|tapioca starch|bột sắn,bột lọc,bột đao,tinh bột khoai mì|
bot_bap|cornstarch|bột ngô,tinh bột bắp,tinh bột ngô|
bot_chien_gion|crispy frying flour|bột tẩm khô chiên giòn,bột chiên tempura,bột tempura|
bot_chien_xu|breadcrumbs|bột xù,vụn bánh mì|
bun|rice vermicelli|bún tươi,bún khô,bún gạo|g,PANTRY,2,,180
mien|glass noodles|miến dong,bún tàu,miến khô|
banh_pho|pho noodles|phở,phở tươi,phở khô|g,PANTRY,2,,180
banh_trang|rice paper|bánh đa nem,bánh đa,bánh tráng cuốn|
banh_mi|bread|bánh mì sandwich,bánh mỳ,ổ bánh mì,bánh mì lát|ổ,PANTRY,5,30,3
mi_trung|egg noodles|mì trứng tươi,mì vắt,mì tươi|g,PANTRY,5,,180
mi_goi|instant noodles|mì tôm,mì ăn liền,mì hảo hảo,mì cốc,mì ly|gói,PANTRY,,,150
mi_y|spaghetti|mỳ ý,spaghetti,mì ống|
nui|macaroni|nui ống,nui xoắn,macaroni|
hu_tieu|kuy teav noodles|hủ tíu,hủ tiếu khô,hủ tiếu dai|
duong|sugar|đường trắng,đường cát,đường kính,đường tinh luyện,đường mía|
duong_phen|rock sugar|đường phèn viên|
muoi|salt|muối ăn,muối hạt,muối biển,muối tinh,muối i-ốt|
tieu|black pepper|hạt tiêu,tiêu đen,tiêu xay,hồ tiêu,tiêu sọ|
hat_nem|seasoning powder|bột nêm,hạt nêm knorr,hạt nêm thịt thăn,knorr|
hat_nem_chay|vegetarian seasoning powder|bột nêm chay,hạt nêm nấm hương|
bot_ngot|msg|mì chính,ajinomoto,bột ngọt ajinomoto|
bot_canh|soup seasoning salt|bột canh i-ốt,bột canh hải châu|
nuoc_mam|fish sauce|mắm,nước mắm nam ngư,nước chấm nam ngư,nước mắm cốt|ml,PANTRY,,,365
nuoc_tuong|soy sauce|xì dầu,nước tương maggi,xì dầu maggi,tàu vị yểu|ml,PANTRY,,,365
dau_hao|oyster sauce|sốt hàu,dầu hàu|ml,PANTRY,180,,180
dau_an|cooking oil|dầu ăn thực vật,dầu thực vật,dầu đậu nành,dầu hướng dương,dầu rán,dầu gạo,dầu simply|ml,PANTRY,,,300
dau_me|sesame oil|dầu vừng,dầu mè đen|ml,PANTRY,,,300
dau_dieu|annatto oil|dầu màu điều,dầu hạt điều màu|ml,PANTRY,,,180
dau_olive|olive oil|dầu ô liu,dầu oliu,olive oil|ml,PANTRY,,,365
giam|vinegar|dấm,dấm gạo,giấm gạo,giấm ăn,giấm táo|ml,PANTRY,,,365
tuong_ot|chili sauce|tương ớt chinsu,sốt ớt|ml,PANTRY,180,,180
tuong_ca|ketchup|sốt cà chua,ketchup,tương cà chua|ml,PANTRY,180,,180
sot_mayonnaise|mayonnaise|mayonnaise,xốt mayonnaise,sốt mayo,mayonaise|g,FRIDGE,90,,
sa_te|chili satay sauce|ớt sa tế,sa tế tôm,sate|g,PANTRY,180,,180
ot_bot|chili powder|bột ớt,ớt khô xay,bột ớt hàn quốc|
bot_nghe|turmeric powder|nghệ bột,tinh bột nghệ|
bot_ca_ri|curry powder|cà ri,bột cari,cari|
ngu_vi_huong|five-spice powder|bột ngũ vị hương,húng lìu|
hoa_hoi|star anise|hồi,đại hồi,tai vị|
que|cinnamon|quế thanh,quế cây,bột quế|
nuoc_cot_chanh|lime juice|nước chanh,nước cốt chanh tươi|ml,FRIDGE,5,60,
nuoc_cot_dua|coconut milk|cốt dừa,nước cốt dừa lon,sữa dừa|ml,PANTRY,3,60,240
nuoc_cot_me|tamarind paste|nước me,cốt me,nước cốt me chua|ml,FRIDGE,14,90,
nuoc_mau|caramel sauce|nước hàng,nước màu dừa,kẹo đắng|ml,PANTRY,,,180
mam_tom|fermented shrimp paste|mắm tôm bắc|g,PANTRY,180,,180
mam_nem|fermented anchovy sauce|mắm cái,mắm nêm pha sẵn|ml,PANTRY,180,,180
mam_ruoc|shrimp paste|ruốc huế,mắm ruốc huế|g,PANTRY,180,,180
chao|fermented tofu|chao trắng,chao đỏ,đậu phụ nhự|g,PANTRY,180,,180
mat_ong|honey|mật ong rừng|ml,PANTRY,,,720
ruou_trang|rice wine|rượu nếp,rượu gạo,rượu nấu ăn,rượu đế|ml,PANTRY,,,720
hanh_phi|fried shallots|hành khô phi,hành tím phi|g,PANTRY,60,,60
bot_no|baking powder|bột nổi,baking powder|
men_no|yeast|men bánh mì,men instant,men khô|
nuoc_mam_chay|vegan fish sauce|mắm chay|ml,PANTRY,,,300
duong_thot_not|palm sugar|đường thốt lốt,thốt nốt|
ruou_vang|wine|vang đỏ,vang trắng,rượu vang đỏ|ml,PANTRY,5,,720
nuoc_dung|broth|nước lèo,nước hầm xương,nước xương|ml,FRIDGE,3,90,
nuoc_dung_ga|chicken broth|nước luộc gà,nước hầm gà,nước súp gà|ml,FRIDGE,3,90,
nuoc_duong|sugar syrup|siro đường,sirup đường,đường nước|ml,FRIDGE,30,,14
nuoc_la_dua|pandan juice|nước cốt lá dứa|ml,FRIDGE,3,60,
vani|vanilla|vanilla,tinh chất vani,bột vani|
duong_bot|powdered sugar|đường xay,đường icing|
duong_nau|brown sugar|đường đen,đường vàng nâu,đường nâu đen|
dua_nao|shredded coconut|dừa bào sợi,dừa sợi,dừa nạo sấy|g,FRIDGE,3,90,120
bot_cacao|cocoa powder|ca cao,bột ca cao,cacao|
chocolate_den|dark chocolate|socola đen,sô cô la đen,chocolate,socola|
muoi_no|baking soda|thuốc muối,baking soda|
kem_pho_mai|cream cheese|cream cheese,phô mai kem|g,FRIDGE,30,,
bot_rau_cau|agar powder|bột thạch,rau câu,bột agar,thạch rau câu bột|
gelatine|gelatin|gelatin,lá gelatine,bột gelatine|
bot_tra_xanh|matcha powder|matcha,bột matcha|
bot_bang|sago pearls|trân châu bột báng,hạt báng|
banh_quy|biscuits|bánh qui,cookies,bánh quy bơ,oreo|
"""


# Một cái/củ/bó... nặng khoảng bao nhiêu gam (ml với chất lỏng). Ước lượng cỡ trung bình ngoài chợ,
# dùng để đổi "3 củ" trong ảnh thành gam và ngược lại.
QUY_DOI = """
thit_heo miếng 300|thit_ba_chi miếng 300|thit_nac_dam miếng 300|suon_non khay 400|suon_heo khay 500|thit_heo_xay khay 300
thit_bo miếng 300|bap_bo miếng 500|thit_bo_xay khay 300|thit_ga con 1500|uc_ga miếng 250|canh_ga cái 90|dui_ga cái 200|chan_ga cái 40
thit_vit con 2000|gio_heo cái 700|cha_lua cây 500|xuc_xich cây 40|lap_xuong cây 45|thit_nguoi gói 200|thit_xong_khoi gói 200|cha_ca miếng 100|kim_chi hộp 500
trung_ga quả 55|trung_vit quả 70|trung_cut quả 11|sua_tuoi hộp 1000|sua_dac lon 380|sua_chua hộp 100|pho_mai miếng 20|bo_lat hộp 200|kem_whipping hộp 1000
tom con 20|muc con 150|ngheu con 15|cua_bien con 400|cua_dong con 25|oc_buou con 20|bach_tuoc con 300|luon con 250|ca_loc con 700|ca_hoi miếng 200
ca_dieu_hong con 700|ca_nuc con 120|ca_thu khúc 200|ca_ngu khúc 250|ca_ro con 100|ca_tram khúc 400|ca_chep con 900|ca_basa miếng 200
ca_rot củ 120|khoai_tay củ 150|khoai_lang củ 200|khoai_mon củ 400|khoai_mi củ 350|cu_cai_trang củ 300|cu_den củ 180|cu_san củ 300|cu_nang củ 25|cu_sen củ 250|su_hao củ 300
su_su quả 250|ca_chua quả 110|dua_leo quả 180|bi_do quả 1200|bi_dao quả 1500|bi_ngoi quả 250|bau quả 800|muop quả 300|kho_qua quả 180|ca_tim quả 200|dau_bap quả 15|dau_que quả 6|dau_dua quả 12|dau_ha_lan quả 5
bap quả 250|bap_non cây 12|ot_chuong quả 150|bap_cai bắp 900|bap_cai_tim bắp 700|cai_thao cây 900|cai_thia cây 120|cai_ngot bó 350|cai_be_xanh bó 350|cai_bo_xoi bó 300|bong_cai_xanh cây 350|bong_cai_trang cây 600
rau_muong bó 400|rau_mong_toi bó 350|rau_den bó 350|rau_ngot bó 300|rau_tan_o bó 300|xa_lach cây 250|xa_lach_xoong bó 250|gia_do gói 300|mang_tay cây 18|bap_chuoi cái 400|bac_ha cây 100|can_tay cây 60|can_tau bó 100|he bó 100
hanh_tay củ 150|hanh_la cây 10|hanh_tim củ 12|boa_ro cây 100|toi củ 45|gung củ 80|rieng củ 80|nghe củ 30|sa cây 25|ot quả 8|ngo_ri bó 40|ngo_gai bó 40|rau_om bó 40|rau_ram bó 50|hung_que bó 50|hung_lui bó 50|tia_to bó 50|thi_la bó 50|la_lot bó 50|ngo_tay bó 40
nam_rom cái 12|nam_huong cái 15|nam_kim_cham gói 150|nam_dui_ga cây 60|nam_bao_ngu cái 15|nam_mo cái 15
chanh quả 80|tac quả 15|thom quả 1000|khe quả 100|chuoi quả 110|tao quả 180|cam quả 180|xoai quả 350|xoai_xanh quả 300|dau_tay quả 18|du_du quả 900|dua_hau quả 3000|nho chùm 500|trai_bo quả 250|chanh_day quả 60|kiwi quả 90|sau_rieng quả 2500|dua_tuoi quả 1500
dau_hu miếng 150|dau_hu_non hộp 280|dau_hu_chien miếng 40|com chén 150|banh_mi ổ 90|mi_goi gói 75|hanh_nhan hạt 1.2|hat_dieu hạt 1.5|dau_phong hạt 0.6|banh_quy cái 12|chocolate_den thanh 100
"""


def quy_doi():
    ra = {}
    for muc in QUY_DOI.replace("\n", "|").split("|"):
        if muc.strip():
            ma, dv, so = muc.split()
            ra["ing_" + ma] = (dv, float(so))
    return ra


def main():
    goc = json.loads((THU_MUC / "ingredient_ids.json").read_text(encoding="utf-8"))
    bang = {}
    for dong in BANG.strip().splitlines():
        ma, en, khac, cat = dong.split("|")
        bang["ing_" + ma] = (en, khac, cat)
    ma_goc = [d["canonicalKey"] for d in goc]
    assert set(ma_goc) == set(bang), set(ma_goc) ^ set(bang)
    assert len({v[0] for v in bang.values()}) == len(bang), "trùng tên tiếng Anh"

    cua = {d["nameVi"].lower(): d["canonicalKey"] for d in goc}  # tên gọi khác không được trùng mã khác
    can = quy_doi()
    assert not set(can) - set(ma_goc), set(can) - set(ma_goc)
    ra = []
    for d in goc:
        ma = d["canonicalKey"]
        en, khac, cat = bang[ma]
        ten = []
        for t in khac.split(","):
            t = t.strip().lower()
            if not t or t == d["nameVi"].lower():
                continue
            if cua.setdefault(t, ma) != ma:
                raise SystemExit(f"'{t}' vừa thuộc {ma} vừa thuộc {cua[t]}")
            ten.append(t)
        mac = MAC_DINH[d["category"]]
        if cat:
            dv, cho, mat, dong, ngoai = cat.split(",")
            mac = (dv, cho, *(int(x) if x else None for x in (mat, dong, ngoai)))
        ngay = {"FRIDGE": mac[2], "FREEZER": mac[3], "PANTRY": mac[4]}
        assert ngay[mac[1]], ma
        long = mac[0] == "ml" or ma == "ing_sua_tuoi"
        doi = [{"fromUnit": "lít", "toUnit": "ml", "factor": 1000}] if long else [
            {"fromUnit": "kg", "toUnit": "g", "factor": 1000}]
        if ma in can:
            doi.append({"fromUnit": can[ma][0], "toUnit": "ml" if long else "g", "factor": can[ma][1]})
        ra.append({"canonicalKey": ma, "nameVi": d["nameVi"], "nameEn": en, "synonyms": ten,
                   "category": d["category"], "isBasicPantry": ma[4:] in GIA_VI_NEN,
                   "defaultUnit": mac[0], "defaultLocation": mac[1],
                   "defaultShelfLifeDays": ngay[mac[1]], "shelfLifeDays": ngay,
                   "unitConversions": doi})
    (THU_MUC / "master_ingredients.json").write_text(
        json.dumps(ra, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(len(ra), "nguyên liệu,", sum(len(x["synonyms"]) for x in ra), "tên gọi khác")


if __name__ == "__main__":
    main()
