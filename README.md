# Smart Kitchen

Quét hóa đơn siêu thị và ảnh nguyên liệu để nhập kho, gợi ý nguyên liệu thay thế khi nấu món Việt.
Repo này hiện chứa phần AI: từ điển nguyên liệu, dữ liệu đã làm sạch, script huấn luyện, bài đo và API.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `ai_service/` | API FastAPI và các model, đổi model bằng `config.json` |
| `data/ingredients/` | `master_ingredients.json` (262 nguyên liệu: tên gọi khác, đơn vị, quy đổi, hạn dùng), `substitutions.csv` (cặp thay thế kèm tỷ lệ và ghi chú vị) |
| `data/training/` | script chuẩn bị dữ liệu và huấn luyện; kết quả sạch trong `output/` |
| `data/evaluation/` | bộ kiểm tra cố định, script đo, kết quả trong `results/` |
| `tests/` | kiểm tra tự động, không cần GPU và mạng |

Ảnh gốc và trọng số model không nằm trên git. Danh sách nguồn ảnh ở `data/training/output/*_photos.csv`.

## Cài đặt

```
# cài torch theo card trước (https://pytorch.org), sau đó
pip install -r ai_service/requirements.txt
```

## Chạy API

```
uvicorn ai_service.api:app --port 8000
```

Mở <http://127.0.0.1:8000/docs> để thử bằng ảnh thật.

- `POST /api/v1/ai/scan-inventory`: form gồm `image`, `mode` (`RECEIPT` hoặc `INGREDIENTS`), không bắt buộc `inventory` (JSON kho hiện tại, để báo trùng) và `remainingQuota`.
- `POST /api/v1/ai/substitute`: JSON gồm `missing`, `inventory`, `ingredientIds`, `recipeId`, `recipeTitle`. Chỉ gợi ý thứ có trong `inventory`.
- `GET /health`: đang dùng model nào cho từng việc.

Lỗi trả về dạng `{"success": false, "error": {"code", "message"}}` với các mã `IMAGE_UNCLEAR`, `IMAGE_INVALID`,
`IMAGE_TOO_LARGE`, `INVALID_REQUEST`, `AI_UNAVAILABLE`. Service không ghi gì vào kho và không lưu ảnh.

## Đổi model

Trong `ai_service/config.json`, mỗi việc là một danh sách theo thứ tự ưu tiên; bản đầu không chạy được thì dùng bản kế:

- `trained`: model tự huấn luyện, đặt trong `models/`
- `gemini`: cần biến môi trường `GEMINI_API_KEY`
- `base`: Qwen3.5-2B gốc; `rapidfuzz`, `table`: cách tạm không cần model

Thử nhanh không sửa file: đặt biến môi trường, ví dụ `AI_RECEIPT=gemini`.

## Huấn luyện lại từ đầu

Chạy ở thư mục gốc, theo thứ tự (card 8 GB là đủ):

```
python data/ingredients/build_master_ingredients.py
python data/training/label_receipts.py            # tải hóa đơn, tạo nhãn
python data/training/select_lvis_photos.py
python data/training/filter_lvis_photos.py
python data/training/add_kaggle_photos.py
python data/training/count_lvis_items.py
python data/training/complete_photo_labels.py     # bù nhãn thiếu
python data/evaluation/build_test_split.py
python data/training/train_name_matcher.py
python data/training/train_substitution.py
python data/training/train_vision_lora.py receipt --epochs 4
python data/training/train_vision_lora.py photo --epochs 3
```

Công thức và tên sản phẩm đã làm sạch có sẵn trong `data/training/output/`. Chỉ khi muốn làm lại chúng thì chạy
`clean_recipes.py`, `label_products.py`, `build_name_pairs.py` (trong `data/training/`) trước `build_test_split.py`.

Sau mỗi model ảnh: `evaluate_vision.py <việc> --lora models/<việc>_lora --split val`, rồi `calibrate_vision.py <việc>`.

## Đo và kiểm tra

```
python data/evaluation/run_benchmark.py trained     # hoặc temporary, gemini
python -m pytest tests -q
```

## Kết quả (01/01/2027)

Đo trọn luồng trên RTX 5050 8 GB, với dữ liệu không dùng để huấn luyện. "Bản tạm" là Qwen gốc + rapidfuzz.
Số liệu ảnh lấy từ `benchmark_trained_photo.json` và `benchmark_temporary_photo.json`, phần còn lại từ `benchmark_trained.json` và `benchmark_temporary.json`.

| Phép đo | Bản tạm | Tự huấn luyện | Mục tiêu |
|---|---|---|---|
| Hóa đơn (128 ảnh, 239 dòng): đúng cả tên, mã, số lượng | 24,7% | 84,5% | 80% |
| Ảnh nguyên liệu (160 ảnh): món tìm thấy | 77,7% | 89,7% | 75% |
| - riêng 52 ảnh cảnh thật nhiều món | 90,2% | 84,5% | 75% |
| Ảnh nguyên liệu: món đưa ra là đúng | 39,0% | 98,1% | |
| Ghép tên (178 tên gõ tay) | 77,5% | 94,9% | |
| Thay thế: gợi ý món ngoài kho (320 kho giả lập) | 0 | 0 | 0 |
| Thời gian một hóa đơn: giữa / lâu nhất | 1,7 / 27,0 giây | 1,4 / 6,1 giây | < 6 giây |
| Thời gian một ảnh: giữa / lâu nhất | 1,0 / 11,3 giây | 0,5 / 4,7 giây | < 6 giây |

Bộ lọc hàng phi thực phẩm và bước nhìn lại ảnh được thêm sau khi xem lỗi trên bộ kiểm tra, nên con số trên ảnh chụp mới
có thể thấp hơn. Hạn dùng, khối lượng một củ/quả và bảng thay thế là ước lượng, cần người soát lại.
