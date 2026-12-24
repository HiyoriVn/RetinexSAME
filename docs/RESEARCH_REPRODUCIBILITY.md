# Research Asset Organization & Reproducibility

Thư mục `research/manifests/` chuẩn bị sẵn cấu trúc sổ đăng ký (registry) để tích hợp các Kaggle notebook, tập dữ liệu, bản sao lưu và trọng số nghiên cứu trong giai đoạn chuẩn hóa tiếp theo mà **không** đưa các tệp nặng hay thông tin đăng nhập (credentials) vào Git.

## Danh sách sổ đăng ký

| Tệp Manifest | Mục đích | Trạng thái hiện tại |
|---|---|---|
| `research/manifests/checkpoint_registry.json` | Theo dõi trọng số mô hình (`V4_best_z.pth`, Baseline, V6) kèm SHA256, kích thước, phụ thuộc và trạng thái. | Đã điền thông tin xác minh từ đề bài (`V4_best_z.pth` SHA256). |
| `research/manifests/dataset_registry.json` | Theo dõi LOL-v2 Real (val=69, test=100) và bộ ảnh mẫu Demo ngoại tuyến. | Đã cấu hình; không đóng gói tập LOL-v2 vào Git. |
| `research/manifests/experiment_registry.csv` | Theo dõi các thí nghiệm chính (V4 + SAME D04 val=69 và test=100). | Đã điền kết quả tham chiếu lịch sử. |
| `research/manifests/historical_reference_results.csv` | Dữ liệu chuẩn để Workspace 6 nạp mặc định, tách biệt tuyệt đối `validation` và `test`. | Đã nạp và kiểm thử trong Workspace 6. |
| `research/manifests/backup_inventory.csv` | Kiểm kê các gói sao lưu nghiên cứu (chỉ điền khi truy cập được tệp thực tế). | Khung chuẩn sẵn sàng điền. |
| `research/manifests/notebook_registry.csv` | Kiểm kê các Kaggle notebook (chỉ điền trong giai đoạn hợp nhất notebook). | Khung chuẩn sẵn sàng điền. |

## Nguyên tắc bảo mật & tái lập
- Tuyệt đối không commit `kaggle.json`, API token, `.venv/`, `__pycache__/`, tập dữ liệu lớn hoặc tệp `.pth` (đã chặn trong `.gitignore`).
- Mọi tệp trọng số phân phối ngoài Git phải được kiểm tra tính toàn vẹn bằng SHA256 thông qua `scripts/verify_environment.py`.
