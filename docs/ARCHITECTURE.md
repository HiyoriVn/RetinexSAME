# Kiến trúc hệ thống — Low-Light Image Enhancement Studio

Tài liệu này trình bày kiến trúc phần mềm và kiến trúc mạng nơ-ron **Retinexformer + SAME V2.1 D04** từ nguyên lý cơ bản, đối chiếu trực tiếp với mã nguồn thực tế để phục vụ buổi bảo vệ đồ án **Xử lý ảnh số**.

---

## 1. Kiến trúc phần mềm phân lớp (Modular Software Architecture)

Ứng dụng tuân thủ nguyên tắc **tách biệt trách nhiệm (Separation of Concerns)** — tầng giao diện (`app/`) **không chứa** mã mạng nơ-ron hay công thức toán học xử lý ảnh trực tiếp:

| Tầng (Layer) | Thư mục / Tệp chính | Vai trò |
|---|---|---|
| **GUI & Workspaces** | `app/ui/`, `app/widgets/` | 6 không gian làm việc PySide6, đồng bộ zoom/pan, thanh trượt Trước/Sau, kiểm tra điểm ảnh. |
| **Async Controllers** | `app/controllers/worker.py` | Chạy `EnhancementPipeline` và `BatchEvaluationWorker` trên `QThread` tách biệt để GUI không bao giờ bị treo. |
| **Pipeline & Metrics** | `core/pipeline.py`, `core/metrics.py`, `core/image_io.py`, `core/device_manager.py`, `core/visualization.py` | Điều phối luồng Backbone → Enhancement → Evaluation; chuẩn hóa RGB/BGR, đệm biên chia hết cho 4, quản lý CPU/CUDA. |
| **Model Registry & Backbone** | `models/retinexformer_arch.py`, `models/retinexformer_adapter.py`, `models/registry.py` | Kiến trúc Retinexformer chuẩn (MIT License), xác minh SHA256 checkpoint, gắn PyTorch Forward Hooks đo kích thước tensor thực tế, hỗ trợ plugin V6. |
| **Algorithm Registry & SAME** | `algorithms/same_adapter.py`, `algorithms/classical/baselines.py`, `algorithms/plugins/v6_placeholder.py` | SAME V2.1 D04 (hỗ trợ nạp mã nguồn SAME gốc hoặc Reference Prototype), các thuật toán cổ điển và slot plugin V6. |

---

## 2. Kiến trúc Retinexformer (Xác minh trực tiếp từ `models/retinexformer_arch.py`)

Cấu hình hiện tại của ứng viên V4:
- `in_channels = 3`, `out_channels = 3`, `n_feat = 40`, `stage = 1`, `level = 2`, `num_blocks = [1, 2, 2]`.
- **Tổng số tham số (đã đo thực tế):** `1,605,923` tham số (~1.61M).

### Sơ đồ tổng thể (Mermaid)

```mermaid
flowchart LR
    IN["Input RGB [B,3,H,W]<br/>Reflect Pad H%4=0, W%4=0"] --> EST["Illumination_Estimator<br/>4->40 (Conv1x1)<br/>40->40 (Conv5x5, groups=4)<br/>40->3 (Conv1x1)"]
    IN --> ORF["ORF: I_lu = I * illu_map + I"]
    EST -->|"illu_map [B,3,H,W]"| ORF
    ORF --> EMB["Denoiser.embedding<br/>Conv3x3(3->40)"]
    EMB --> E0["Encoder L0<br/>IGAB(40, h=1, b=1)<br/>Down Conv4x4 s=2"]
    EST -->|"illu_fea [B,40,H,W]"| E0
    E0 --> E1["Encoder L1<br/>IGAB(80, h=2, b=2)<br/>Down Conv4x4 s=2"]
    E1 --> BN["Bottleneck<br/>IGAB(160, h=4, b=2)"]
    BN --> D0["Decoder L1<br/>ConvT(160->80) + Skip + 1x1 + IGAB(2)"]
    E1 -.->|"Skip [B,80,H/2,W/2]"| D0
    D0 --> D1["Decoder L0<br/>ConvT(80->40) + Skip + 1x1 + IGAB(1)"]
    E0 -.->|"Skip [B,40,H,W]"| D1
    D1 --> MAP["Mapping Conv3x3(40->3) + I_lu"]
    MAP --> SAME["SAME V2.1 D04<br/>Parallel CLAHE + Multiscale Detail"]
```

*(Tệp nguồn Mermaid có thể chỉnh sửa cho slide: [docs/diagrams/retinexformer_same_architecture.mmd](diagrams/retinexformer_same_architecture.mmd))*

### Giải thích chi tiết từng khối (Từ nguyên lý cơ bản)

1. **One-stage Retinex-based Framework — ORF (`RetinexFormer_Single_Stage`, dòng 324–340):**
   - **Tại sao cần:** Các phương pháp Retinex cổ điển hay 2-stage phải tách $I = R \odot L$ rồi mới khử nhiễu riêng lẻ, dễ khuếch đại nhiễu ở vùng tối. ORF gộp thành 1 giai đoạn thống nhất: ước lượng bản đồ sáng sơ bộ rồi chiếu trực tiếp vào bộ phục hồi Transformer.
   - **Phép toán thực tế:** `illu_fea, illu_map = self.estimator(img)`, sau đó `input_img = img * illu_map + img`, cuối cùng `output_img = self.denoiser(input_img, illu_fea)`.
2. **Illumination Estimator (`Illumination_Estimator`, dòng 95–121):**
   - Tính trung bình theo kênh màu `mean_c = img.mean(dim=1).unsqueeze(1)` tạo thành tensor 4 kênh `[B, 4, H, W]`.
   - Qua `conv1`: `Conv2d(4, 40, k=1)` → `depth_conv`: `Conv2d(40, 40, k=5, pad=2, groups=4)` (chú ý trong mã nguồn gốc `groups=n_fea_in=4`, không phải full depthwise 40!) tạo ra `illu_fea [B, 40, H, W]`.
   - Qua `conv2`: `Conv2d(40, 3, k=1)` tạo ra `illu_map [B, 3, H, W]`.
3. **Illumination-Guided Multi-head Self-Attention — IG_MSA (`IG_MSA`, dòng 125–179):**
   - **Điểm đột phá:** Thay vì tính attention giữa mọi cặp điểm ảnh ($O((HW)^2)$ rất nặng), `IG_MSA` chuyển vị Q, K, V để tính **Channel-wise Self-Attention** có ma trận attention kích thước $d \times d$ với độ phức tạp $O(HW \cdot d^2)$ tuyến tính theo số điểm ảnh!
   - Trước khi tính attention, nhánh Value được điều biến bởi đặc trưng chiếu sáng: `v = v * illu_attn`. Điều này giúp Transformer biết vùng nào đang tối (nhiều nhiễu) và vùng nào sáng để phân bổ trọng số phục hồi phù hợp.
   - Cộng thêm nhánh `pos_emb` gồm 2 lớp `Conv2d(dim, dim, 3, padding=1, groups=dim)` nối qua `GELU` để giữ thông tin vị trí không gian cục bộ.
4. **FeedForward & IGAB (`FeedForward`, `IGAB`, dòng 182–230):**
   - Mỗi khối `IGAB` lặp `num_blocks` lần: `x = IG_MSA(x, illu) + x`, rồi `x = PreNorm(FeedForward)(x) + x`.
   - `FeedForward` mở rộng kênh lên `4 * dim` bằng `Conv1x1`, lọc cục bộ bằng `DWConv3x3`, kích hoạt `GELU`, rồi nén lại `dim`.
5. **U-Net Encoder / Decoder (`Denoiser`, dòng 233–321):**
   - **Downsampling:** `Conv2d(c, 2c, kernel_size=4, stride=2, padding=1)` cho cả `fea` và `illu_fea`.
   - **Upsampling:** `ConvTranspose2d(2c, c, kernel_size=2, stride=2)` rồi `torch.cat` với skip connection từ encoder, nén kênh bằng `Conv1x1(2c -> c)`, và tinh chỉnh bằng `IGAB`.
   - **Global Residual:** `out = self.mapping(fea) + x` (cộng lại `I_lu`), giúp mạng chỉ cần học phần dư khử nhiễu và cân bằng màu.
   - **Ràng buộc kích thước:** Do 2 lần stride-2 downsampling (`level=2`), chiều cao $H$ và chiều rộng $W$ phải chia hết cho 4. `core/image_io.py` tự động thực hiện `reflect` padding trước khi suy luận và cắt chính xác về kích thước gốc `(orig_H, orig_W)`.

---

## 3. Pipeline hậu xử lý SAME V2.1 D04

- **Mục đích:** Bù đắp đặc tính hơi mịn/giảm tương phản cục bộ của mạng nơ-ron bằng cách tăng cường tương phản cục bộ (CLAHE) kết hợp khuếch đại chi tiết đa tỷ lệ có kiểm soát nhiễu (Structure-Aware).
- **Cấu hình D04:** `CLAHE clip_limit = 6`, `multiscale gains = (12, 6, 0.5)`, `detail_mix = 0.25`, `gamma = 0.95`, `fusion_mode = parallel`, `alpha = 1.0`.
- **Trạng thái xác minh:** Do tệp mã nguồn SAME gốc của nghiên cứu chưa có trong workspace, `algorithms/same_adapter.py` cung cấp sẵn giao diện nạp mã nguồn gốc (`authoritative_source_path`) đồng thời chạy một **Reference Prototype** minh bạch với đầy đủ bản đồ trung gian thực tính.
