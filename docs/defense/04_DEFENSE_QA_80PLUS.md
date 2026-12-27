# 08D. Defense Questions & Technical Answers (84 Questions)

---

## I. Core Scientific & Metric Trade-off Questions (Mandatory Deep-Dive)

1. **Vì sao Z-Reference cao nhưng PSNR và SSIM lại giảm?**
   Z-Reference thưởng cho độ sáng cao (MLI), độ tương phản lớn (CI), phân bố độ sáng rộng (Entropy) và biên sắc nét (AG). Trong khi đó, PSNR/SSIM đo độ gần tuyệt đối với ảnh Ground Truth (GT). Khi SAME D đẩy CI lên `0.2858` và AG lên `0.1690` (cao hơn nhiều so với ảnh GT tự nhiên), sai lệch từng điểm ảnh so với GT tăng mạnh nên PSNR giảm từ `16.63 dB` (M01) xuống `12.06 dB` (M05) và SSIM giảm từ `0.7817` xuống `0.3452`.
2. **Vì sao chính ảnh Ground Truth (GT) lại có Z-Reference thấp hơn ảnh qua SAME?**
   Ảnh GT của LOL-v2 Real là ảnh chụp ánh sáng tự nhiên nên độ tương phản và độ sắc nét ở mức vừa phải, không bị kéo dãn histogram (CLAHE) hay khuếch đại biên đa tỷ lệ (`gains=[12, 6, 0.5]`). Do công thức Z-Reference không có cận trên (upper penalty) cho CI và AG, ảnh tăng cường mạnh có thể đạt Z cao hơn cả GT.
3. **Vì sao Zero-DCE + CLAHE có thể đạt Z-Reference rất cao?**
   Zero-DCE kéo sáng phi tuyến mạnh (tăng MLI) và CLAHE kéo dãn histogram cục bộ (tăng đồng thời CI, Entropy và AG). Tuy nhiên, việc tăng đồng thời nhiễu ở vùng tối khiến PSNR/SSIM giảm sâu và chất lượng thị giác có thể bị gắt/nhiễu.
4. **Average Gradient (AG) cao có phải luôn là chi tiết thật không?**
   **Không.** AG đo độ lớn sai phân bậc nhất $\sqrt{\Delta_x^2 + \Delta_y^2}$, nên nhiễu hạt (sensor noise), viền giả (haloing) hay răng cưa đều làm AG tăng vọt giống như chi tiết thật. Đây là lý do SAME phải có nhánh ước lượng cấu trúc $S$ và nhiễu $\sigma_n$ để kìm hãm khuếch đại ở vùng phẳng.
5. **Vì sao V5 và V6 Learnable Fusion không được chọn làm mô hình Competition?**
   Các mô hình Learnable Fusion (`B/500`, `E/250`) tối ưu tốt cho phục hồi trung thực (`M09 E/250` đạt PSNR `18.06 dB`, SSIM `0.7974` — cao nhất toàn bộ 10 phương pháp), nhưng vì bị ràng buộc `tone_bound` nhỏ (`0.04`–`0.08`) và penalty vùng phẳng nên Z-Reference chỉ đạt `2.05`–`2.10` (hoặc `3.60`–`3.64` khi ghép D04), thấp hơn `M05 SAME D` (`3.9212`) và `M04 SAME F` (`3.6853`).
6. **Vì sao M05 (SAME D) được chọn cho Competition Mode?**
   `M05 SAME D` đạt **val_Z cao nhất (`3.37212`)** trên tập validation (69 ảnh) trước khi chạy final benchmark trên tập test. Trên test (100 ảnh), M05 vượt M02 D04 trên **100/100 ảnh** với $\Delta Z = +0.251881$ (canonical `paired_bootstrap.csv` 95% CI **`[0.240312, 0.264415]`**; kiểm chứng độc lập `seed=42, B=10,000`: `[0.240312, 0.264148]`).
7. **Tại sao phải đánh giá trên toàn bộ 100 ảnh test thay vì chọn vài ảnh đẹp nhất?**
   Chọn ảnh đẹp nhất (cherry-picking) gây thiên lệch thống kê và che giấu các trường hợp suy giảm chất lượng. Đánh giá đủ 100 ảnh test (1.000 lượt đánh giá cho 10 phương pháp) kèm paired bootstrap mới chứng minh được tính nhất quán toàn cục.
8. **Tại sao tập test đã từng được quan sát trong V4 không thể gọi là hoàn toàn unseen?**
   Vì kiến trúc/checkpoint V4 từng được đánh giá và phân tích lỗi trên chính tập 100 ảnh LOL-v2 Real Test trong giai đoạn nghiên cứu V4 trước đó. Do đó, báo cáo minh bạch ghi rõ đây không phải blind holdout tuyệt đối.
9. **Những phần nào do nhóm phát triển và những phần nào kế thừa nghiên cứu trước?**
   - **Kế thừa (MIT License):** Kiến trúc `RetinexFormer` (ICCV 2023) trong `models/retinexformer_arch.py`.
   - **Nhóm phát triển:** Quy trình fine-tuning metric-aware V4, pipeline hậu xử lý SAME V2.1 D04 (`same_v21.py`, `same_enhancement.py`), nhóm phương pháp giải tích V6 (`v6_analytical.py`: `SAME_D`, `SAME_F`, `Tone_pilot`), mạng `V6LearnableFusion` / `CapacityFusion` (26.642 tham số), hệ thống benchmark tái lập, và toàn bộ phần mềm desktop 7 workspace (`RetinexSAME`).
10. **Con số Z-Reference `3.921185` của M05 được tính chính xác như thế nào?**
    Từ trung bình 100 ảnh test của M05: `MLI=0.550949, CI=0.285799, E=7.629570, AG=0.169039`. Chuẩn hóa từng chỉ số theo $\mu=[0.25346, 0.14870, 6.67920, 0.05878]$ và $\sigma=[0.046519, 0.045692, 0.331280, 0.032478]$ (ddof=0) thu được 4 z-score `[6.3950, 3.0005, 2.8688, 3.3949]`, lấy trung bình cộng ra đúng **`3.921185`**. Do phép chuẩn hóa tuyến tính với $(\mu, \sigma)$ cố định, trung bình Z từng ảnh bằng chính xác Z của trung bình metric (sai lệch `< 4.44e-15`).

---

## II. Dataset & Split (11–18)
11. **Kích thước chia tập LOL-v2 Real?** 620 Train, 69 Validation, 100 Test (tổng 789 cặp ảnh Low/Normal thực tế).
12. **Vì sao tách riêng tuyệt đối Validation (69) và Test (100) trên giao diện?** Để ngăn data leakage và không so sánh khập khiễng giữa hai phân bố có độ sáng/độ phức tạp khác nhau (`val_Z` của M05 là `3.372` trong khi `test_Z` là `3.921`).
13. **Độ phân giải ảnh LOL-v2 Real là bao nhiêu?** Chủ yếu `400×600` (chia hết cho 4); phần mềm vẫn hỗ trợ mọi kích thước lẻ nhờ reflect padding rồi crop về đúng kích thước gốc.
14. **Tại sao không đưa bộ ảnh LOL-v2 vào GitHub?** Tôn trọng bản quyền bộ dữ liệu và tránh phình dung lượng Git (~1 GB); kiểm chứng cục bộ đọc trực tiếp từ `LOL-v2.zip` trong RAM.
15. **Ảnh đầu vào thực tế ngoài LOL-v2 có chạy được không?** Có, hỗ trợ PNG/JPG/BMP/TIFF mọi kích thước $\ge 4\times 4$, kể cả ảnh xám (tự chuyển 3 kênh RGB) và ảnh không có Ground Truth (`PSNR/SSIM = N/A`).
16. **Tại sao không tự resize ảnh lớn để chạy nhanh hơn?** Resize làm thay đổi phổ tần số, làm sai lệch hoàn toàn AG, Entropy, PSNR, SSIM so với quy trình nghiên cứu; phần mềm giữ nguyên độ phân giải gốc.
17. **Khi Ground Truth khác kích thước ảnh đầu vào thì xử lý thế nào?** Bỏ qua GT, phát cảnh báo rõ ràng và hiển thị `N/A` cho PSNR/SSIM/MAE/MSE.
18. **Ảnh mẫu `samples/` dùng để làm gì?** Là ảnh mẫu offline tích hợp sẵn để demo nhanh không cần tải LOL-v2; luôn phân biệt rõ với kết quả benchmark Kaggle 100 ảnh.

## III. Kiến trúc Retinexformer & Fusion (19–28)
19. **Retinexformer V4 có bao nhiêu tham số?** Chính xác **1.605.701** tham số (`in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1,2,2]`), được đóng băng hoàn toàn khi inference.
20. **Illumination Estimator hoạt động ra sao?** Nối ảnh RGB với trung bình kênh `mean_c` thành 4 kênh → Conv 1×1 → Depthwise Conv 5×5 → Conv 1×1 xuất `illu_fea` (40 kênh) và `illu_map` (3 kênh).
21. **Tại sao IG-MSA nhanh hơn Self-Attention chuẩn của ViT?** Vì tính attention trên chiều kênh (`C × C`) thay vì chiều không gian (`HW × HW`), nên độ phức tạp tuyến tính theo số pixel $O(HW)$.
22. **Tại sao cần padding phản chiếu (`reflect`) đến bội số của 4?** Vì Denoiser U-Net có 2 tầng `FeaDownSample` (stride 2), tổng hệ số giảm mẫu là $2^2 = 4$. Reflect padding tránh tạo biên giả sắc như zero-padding.
23. **V6LearnableFusion và CapacityFusion có bao nhiêu tham số?** Chính xác **26.642** tham số (nhỏ hơn 60 lần so với V4), gồm 4 tầng Conv 3×3 SiLU (`12→32→32→32→16`) và 1 đầu Conv 1×1 (`16→2`).
24. **12 kênh đầu vào của Fusion CNN gồm những gì?** `low` (3), `v4` (3), `low_y` (1), `v4_y` (1), `v4_base` (1), `v4_hf` (1), `proposal` (1), `reliability` (1).
25. **Khác biệt giữa `V6LearnableFusion` (B, C) và `CapacityFusion` (D, E)?** `CapacityFusion` kế thừa `V6LearnableFusion` và tham số hóa `tone_bound` (`0.04` ở D/500 và `0.08` ở E/250) để mở rộng biên độ chỉnh tông màu có kiểm soát.
26. **Tại sao đầu ra Fusion có `4 * y * (1 - y)`?** Là hàm bảo vệ vùng tối ($y \to 0$) và vùng cháy sáng ($y \to 1$), đạt cực đại $1.0$ ở vùng trung tính $y = 0.5$.
27. **Tại sao Fusion kẹp `correction` trong `[-min_c(v4), 1 - max_c(v4)]`?** Để đảm bảo $I_{\text{fused}} = I_{\text{V4}} + \text{correction} \in [0, 1]$ trên cả 3 kênh RGB mà không làm lệch màu (chroma shift) do cắt ngọn từng kênh riêng lẻ.
28. **Tại sao không cần cài toàn bộ BasicSR?** Kiến trúc `RetinexFormer_arch.py` hoàn toàn độc lập (chỉ dùng PyTorch và `einops`), loại bỏ rủi ro xung đột phiên bản BasicSR trên Python 3.13/Windows.

## IV. Toán học & Xử lý ảnh số (29–38)
29. **Tại sao SAME xử lý trên kênh $L^*$ của CIELAB thay vì trực tiếp trên RGB?** Tách biệt độ sáng ($L^*$) khỏi sắc độ ($a^*, b^*$) giúp tăng cường tương phản/chi tiết mà không làm biến đổi màu sắc tự nhiên.
30. **Tại sao dùng `skimage.color.rgb2lab` thay vì `cv2.cvtColor(..., COLOR_RGB2LAB)`?** `skimage` tính trực tiếp trên `float64 [0, 1]` và khớp tuyệt đối với `competition_metrics.py` trên Kaggle; OpenCV lượng tử hóa 8-bit nội bộ gây sai lệch số học.
31. **Phân biệt `ddof=0` và `ddof=1` trong Contrast Index (CI)?** `ddof=0` là độ lệch chuẩn tổng thể chia cho $N$ (đúng với `L.std(ddof=0)` trong `competition_metrics.py`); `ddof=1` chia cho $N-1$.
32. **Phân biệt công thức AG có và không có $\sqrt{2}$?** `competition_metrics.py` dùng `np.sqrt(dx**2 + dy**2).mean()` (**không** chia $\sqrt{2}$). Phiên bản repo cũ chia $\sqrt{2}$ đã được phát hiện và sửa về công thức chuẩn trong Phase 03.
33. **Tại sao Entropy phải lượng tử hóa `np.rint(L * 255).astype(np.uint8)` trước khi lập histogram?** Vì $L$ là số thực liên tục; histogram 256 bins đòi hỏi rời rạc hóa về $\{0, \dots, 255\}$ với hàm làm tròn chuẩn `rint`.
34. **Giá trị Entropy tối đa của ảnh 8-bit là bao nhiêu?** $\log_2(256) = 8.0$ bits (khi phân bố đều hoàn toàn trên 256 mức xám); ảnh hằng số có Entropy $= 0$.
35. **`fusion_mode="parallel"` khác `"sequential"` trong SAME V2.1 ra sao?** `parallel` cộng độc lập `contrast_delta + detail_delta` vào `L` gốc rồi mới qua `soft_luminance_limit`, tránh việc nhánh chi tiết khuếch đại quá đà nhiễu đã bị CLAHE kéo lên.
36. **`detail_mix = 0.25` trong D04 có ý nghĩa gì?** Nguồn trích xuất chi tiết là `0.75 * L + 0.25 * L_clahe`, cân bằng giữa độ sạch của ảnh gốc và khả năng lộ chi tiết vùng tối sau CLAHE.
37. **`soft_luminance_limit` giải quyết vấn đề gì?** Nén mượt các giá trị độ sáng vượt ngưỡng cao thay vì cắt cứng (`clip`), tránh mất chi tiết vùng sáng (highlight clipping).
38. **`gamut_safe_lab2rgb` làm gì?** Khi $L^*$ tăng mạnh, một số điểm $(L^*, a^*, b^*)$ rơi ra ngoài không gian màu sRGB hợp lệ; hàm thu hẹp sắc độ an toàn để tránh bệt màu.

## V. Training, Loss Functions & Ablation (39–48)
39. **V4 được huấn luyện với learning rate và số vòng lặp bao nhiêu?** `lr = 2e-5` giảm về `2e-6`, tối đa `5000` iterations, `batch_size = 8`, `patch_size = 128`, `grad_clip = 1.0`, AMP enabled (`V4_pilot.json`).
40. **Tại sao trong V4 có trọng số `ag: 3.0` và `noise: 2.0` song song?** Để kéo tăng độ sắc nét (AG) nhưng đồng thời phạt khuếch đại nhiễu vùng phẳng.
41. **Fusion D và E được huấn luyện bao nhiêu iteration?** Tối đa `500` iterations (`lr=3e-4`, AdamW `wd=1e-4`, FP32, `frozen_v4=True`); D chọn checkpoint `iter 500`, E chọn checkpoint `iter 250` dựa trên validation (`pilot_configurations.json`).
42. **Tại sao Fusion F bị bỏ qua (`F_skipped: true`)?** Theo `pilot_configurations.json`, kết quả sàng lọc `fixed_capacity_decision.json` xác định không cần chạy thêm pilot F.
43. **Khác biệt cốt lõi giữa `M04 SAME_F` và `M05 SAME_D`?** `SAME_F` chỉ bơm chi tiết dẫn hướng từ ảnh Low có trọng số độ tin cậy trước D04; `SAME_D` kết hợp song song cả nhánh `detail` (`v4_hf`) lẫn nhánh `tone` (`local_high`) trước D04 nên đẩy AG và CI mạnh hơn.
44. **Tại sao `M04 SAME_F` thống trị Pareto (dominates) `M02 D04` trên cặp `(Z, PSNR)`?** Vì `M04` có đồng thời `Z` cao hơn (`3.6853 > 3.6693`) và `PSNR` cao hơn (`12.6014 > 12.5587`).
45. **Tại sao `M02 D04` vẫn nằm trên biên Pareto của `(Z, SSIM)`?** Vì `M02` có `SSIM = 0.4104` cao hơn `M04` (`0.3955`), tạo đánh đổi hợp lệ giữa Z và SSIM.
46. **Tại sao `M09 E/250` có PSNR cao hơn `M01 V4` tới `+1.43 dB`?** Vì mạng CapacityFusion (`tone_bound=0.08`) học hiệu chỉnh sai số tông màu toàn cục/cục bộ của V4 mà không phá vỡ cấu trúc ảnh.
47. **Khi gắn D04 sau `E/250` (`M10`), điều gì xảy ra?** Z nhảy vọt từ `2.0487` lên `3.5990`, nhưng PSNR giảm từ `18.06 dB` xuống `12.94 dB` — chứng minh D04 là nguồn chính tạo ra sự đánh đổi Z–PSNR.
48. **Có thực hiện bất kỳ bước huấn luyện hay tinh chỉnh tham số nào trên tập test không?** **Tuyệt đối không.** Mọi checkpoint và tham số đều được khóa từ giai đoạn validation.

## VI. Metric, Data Leakage & Reproducibility (49–62)
49. **Z-Reference có phải điểm leaderboard chính thức của cuộc thi không?** **Chưa xác nhận (`OFFICIAL SCORING NOT VERIFIED`).** Z-Reference là điểm nghiên cứu theo ma trận tham chiếu cố định 5×4.
50. **Tại sao không được tính lại `MU/SIGMA` theo ảnh người dùng hoặc tập test?** Tính lại trên tập test hoặc 1 ảnh sẽ làm điểm Z thay đổi tùy tập dữ liệu (thậm chí bằng 0 trên 1 ảnh), phá vỡ khả năng so sánh khách quan giữa các phương pháp.
51. **Validation regression trên Kaggle đạt kết quả thế nào?** `690` lượt đánh giá (`69 ảnh × 10 phương pháp`), **10/10 PASS**.
52. **Tại sao tính lại độc lập từ `test_metrics_per_image.csv` lại quan trọng?** Để chứng minh bảng `FINAL_RESULTS.csv` không bị chỉnh sửa thủ công hay lỗi tổng hợp; kết quả sai lệch cực đại chỉ `4.44 × 10⁻¹⁶` (sai số dấu phẩy động máy tính).
53. **Kiểm chứng tái lập Kaggle cục bộ (Phase 05) cho kết quả ra sao?** Trên 10 ảnh LOL-v2 Real Test thật đọc trực tiếp từ ZIP: Level 1 (từ V4 cache, 100 lượt) đạt **100/100 PASS** (`max |ΔZ| = 0.000426`, `max |ΔPSNR| = 0.00132 dB`, `max |ΔSSIM| = 0.000013`), **72/100 bit-exact pixel identical**; Level 2 (fresh V4 CPU vs Kaggle CUDA cache, 10 ảnh) có sai lệch tối đa chỉ **1/255** (`mean MAE = 0.000216`, `max |ΔZ| = 0.000014`).
54. **Vì sao fresh V4 trên CPU lệch ±1/255 so với Kaggle CUDA cache?** Do thứ tự cộng dấu phẩy động FP32 khác nhau giữa nhân tính toán CPU (AVX/oneDNN) và GPU (cuDNN), dẫn đến vài điểm ảnh nằm sát ranh giới `.5` khi làm tròn sang `uint8` bị lệch 1 mức.
55. **Phân biệt `pixel equality` và `metric parity`?** `pixel equality` đòi hỏi từng byte pixel giống hệt (`np.array_equal`); `metric parity` đòi hỏi sai khác metric nằm trong ngưỡng cho phép (`|ΔZ| ≤ 0.002, |ΔPSNR| ≤ 0.02, |ΔSSIM| ≤ 0.002`). Báo cáo tách bạch hai khái niệm này và không dùng metric parity để tuyên bố pixel-identical.
56. **Tại sao phải truyền ảnh `uint8` RGB vào `same_v21` và `competition_metrics.py` thay vì `float32`?** Để đảm bảo quá trình lượng tử hóa trung gian giống hệt pipeline Kaggle (nơi đầu ra V4/Fusion được lưu hoặc chuyển về `uint8` trước khi qua SAME/evaluator).
57. **SHA256 của `V4_best_z.pth` dùng để làm gì?** Đảm bảo không nạp nhầm checkpoint cũ/hỏng hoặc từ thư mục backup; khớp chính xác `fdd3c73bca95bd092cb1c9798eae9addf30e26cc6c7bc4774a829fd6224b29fe` (`6,478,539` bytes).
58. **Tại sao `models/retinexformer_arch.py` trên Windows có kích thước 12.682 B khác 12.244 B trên Kaggle?** Do Git trên Windows chuyển đổi ký tự xuống dòng LF (`\n`) thành CRLF (`\r\n`). Nội dung sau khi chuẩn hóa LF hoàn toàn giống nhau 100%, không sửa đổi toán học.
59. **Tại sao dùng `torch.load(..., weights_only=True)` và `strict=True`?** `weights_only=True` ngăn thực thi mã pickle độc hại; `strict=True` đảm bảo không thiếu hoặc thừa bất kỳ tầng trọng số nào.
60. **Vì sao không dùng ảnh Ground Truth làm đầu vào enhancement?** Vi phạm nguyên tắc suy luận thực tế (test-time leakage); trong code `v6_analytical.py` và `v6_engine.py`, GT chỉ được truyền vào `evaluate_image` sau khi đã sinh xong ảnh đầu ra.
61. **Bootstrap 95% CI `[0.240312, 0.264415]` (canonical `paired_bootstrap.csv`) của M05 vs M02 có ý nghĩa gì?** Khoảng tin cậy hoàn toàn dương và cách rất xa 0 (kiểm chứng độc lập `seed=42, B=10,000` cho `[0.240312, 0.264148]`), chứng tỏ mức tăng Z của M05 so với M02 có ý nghĩa thống kê rất cao trên tập test 100 ảnh.
62. **Nếu hội đồng hỏi có tuyên bố vượt trội mọi mô hình SOTA khác không?** **Không.** Nghiên cứu chỉ so sánh có kiểm soát giữa 10 cấu hình đóng băng (`M01`–`M10`) trên LOL-v2 Real dưới cùng một giao thức đánh giá.

## VII. Software Engineering, Demo & Hạn chế (63–84)
63. **Tại sao ứng dụng dùng `QThread` cho suy luận?** Để không làm đơ giao diện PySide6 khi chạy Retinexformer V4 hoặc xử lý hàng loạt trên CPU.
64. **Cơ chế tái sử dụng V4 Backbone trong chế độ Compare tiết kiệm bao nhiêu thời gian?** V4 chạy 1 lần (~2.36 s cho ảnh 240×320 CPU) thay vì 10 lần (~23.6 s), giảm ~90% chi phí backbone.
65. **Ứng dụng xử lý thế nào khi người dùng chạy trên máy không có GPU CUDA?** `DeviceManager.resolve_device` tự động fallback sang CPU mượt mà mà không sập ứng dụng.
66. **Khi gặp ảnh hỏng, ảnh quá nhỏ (`<4×4`), hoặc thiếu VRAM thì sao?** Bắt lỗi tường minh, hiện thông báo rõ ràng, không làm crash ứng dụng và không âm thầm resize ảnh.
67. **Vì sao Workspace 6 gắn nhãn `[KAGGLE BENCHMARK ĐÃ LƯU]`?** Để phân biệt rạch ròi dữ liệu nghiên cứu 100 ảnh đã chạy trên Kaggle với kết quả suy luận trực tiếp trên máy cục bộ.
68. **Số liệu trong Workspace 6 có bị hardcode không?** **Không**, được đọc động từ các file CSV gốc trong `research/final_benchmark/`.
69. **Tensor shapes trong Workspace 3 (Architecture Explorer) lấy từ đâu?** Đo trực tiếp bằng **PyTorch Forward Hooks** thực tế khi chạy suy luận, không phải con số gõ tay.
70. **Intermediate maps trong Workspace 2 (Algorithm Analysis) có phải dữ liệu thật không?** Có — lấy trực tiếp từ `Illumination_Estimator` hook và `same_v21(..., return_maps=True)`; bản đồ nào không có ở thuật toán hiện tại được đánh dấu rõ không khả dụng.
71. **Mathematical Lab (Workspace 4) có bao nhiêu bài minh họa?** 18 bài minh họa số tương tác (từ RGB→Lab L đến Z-Score) cho phép sửa ma trận trực tiếp và tính từng bước ngay trong buổi bảo vệ.
72. **Batch Processing hỗ trợ ghép Ground Truth thế nào?** Tự động ghép theo tên tệp hoặc mã số ID (ví dụ `low00693.png` ↔ `normal00693.png`), báo lỗi riêng từng ảnh hỏng và xuất `per_image.csv`, `aggregate.csv` cùng ảnh PNG.
73. **Hai gói ZIP triển khai offline chứa gì?** `RetinexSAME_V6_Release.zip` chứa mã nguồn, 5 checkpoint frozen, config, sample, benchmark và script kiểm tra; `RetinexSAME_V6_Research_Evidence.zip` chứa toàn bộ bằng chứng nghiên cứu, CSV kiểm toán, biểu đồ và tài liệu bảo vệ.
74. **Tại sao máy mới hoàn toàn không có internet vẫn cần wheelhouse?** Vì gói ZIP không nhúng `.venv` (tránh phình >2 GB và phụ thuộc máy); `docs/OFFLINE_DEPLOYMENT.md` hướng dẫn rõ cách tạo `wheelhouse/` bằng `pip download`.
75. **Vì sao kiểm thử GPU trên máy hiện tại ghi `GPU BLOCKED`?** Ổ `C:` chỉ còn 9.29 GB trống, không đủ giải nén wheel CUDA PyTorch (~8 GB tạm); theo nguyên tắc không tự xóa dữ liệu người dùng, giữ bản CPU ổn định và cung cấp lệnh khôi phục CUDA riêng.
76. **Tại sao không merge `feat/v6-final-implementation` vào `dev/low-light-studio` hay `main` ngay?** Tuân thủ quy trình kiểm soát chất lượng: chờ tác giả duyệt báo cáo cuối cùng (`FINAL_READINESS_REPORT.md`) trước khi merge.
77. **Trong buổi bảo vệ, nếu máy chiếu lag hoặc không kịp chạy 10 phương pháp thì xử lý thế nào?** Dùng ngay 3 Preset (`M05`, `M04`, `M09`) trên ảnh mẫu `240×320` (~3 giây tổng trên CPU) hoặc mở trực tiếp Workspace 6 (Saved Kaggle Benchmark & `figures/`).
78. **Hạn chế lớn nhất về mặt chất lượng ảnh của `M05 SAME_D` là gì?** Đẩy tương phản và độ sắc nét rất mạnh khiến vùng tối dễ lộ nhiễu hạt và sai lệch màu/độ sáng so với ảnh GT (PSNR `12.06 dB`, SSIM `0.3452`).
79. **Nếu người dùng muốn ảnh đẹp tự nhiên, ít nhiễu thì nên chọn chế độ nào?** Chọn **Restoration Mode (`M09 E/250`)** (`PSNR = 18.06 dB`, `SSIM = 0.7974`) hoặc **M01 V4** (`PSNR = 16.63 dB`, `SSIM = 0.7817`).
80. **Nếu người dùng muốn cân bằng giữa Z cao và độ trung thực thì chọn gì?** Chọn **Balanced Mode (`M04 SAME_F`)** (`Z = 3.6853`, `PSNR = 12.60 dB`, `SSIM = 0.3955`).
81. **Tại sao bộ test tự động có 3 test `SKIPPED`?** Gồm 2 test CUDA GPU (chưa cài wheel CUDA do ổ C đầy) và 1 test Kaggle bundle import (chỉ kích hoạt khi import ZIP bundle kiểu cũ); toàn bộ 42 test thực thi khác đều **PASS 100%**.
82. **Làm sao kiểm tra nhanh tính toàn vẹn của cả hệ thống trước khi vào phòng bảo vệ?** Chạy 2 lệnh: `.\.venv\Scripts\python.exe verify_assets.py` (15/15 OK) và `.\.venv\Scripts\python.exe check_environment.py` (`STATUS: READY`).
83. **Có thể mở rộng thêm thuật toán mới (V7) vào phần mềm không?** Có — kiến trúc tách biệt `ModelRegistry`, `AlgorithmRegistry` và `CANONICAL_METHODS` trong `core/v6_engine.py` cho phép đăng ký thêm phương pháp mới mà không sửa UI.
84. **Đóng góp tổng thể của đồ án này là gì?** Hoàn chỉnh một nghiên cứu có kiểm chứng định lượng rõ ràng về đánh đổi giữa điểm không tham chiếu (Z-Reference) và độ trung thực phục hồi (PSNR/SSIM) trên Retinexformer + SAME + V6 Fusion, đi kèm phần mềm nghiên cứu tái lập đầy đủ có thể demo thực tế.
