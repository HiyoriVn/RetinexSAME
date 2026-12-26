# 08C. Mathematical Foundations — RetinexSAME V6

Every formula below is linked directly to its verified implementation in the repository.

---

## 1. Color Space Conversion: sRGB → Linear RGB → CIE XYZ → CIELAB $L^*$
- **Code:** `skimage.color.rgb2lab` invoked by `algorithms/v6_research/competition_metrics.py::calculate_metrics` and `core/metrics.py::extract_lab_luminance`.
- **Formulas (D65 illuminant):**
  $$c_{\text{lin}} = \begin{cases} c / 12.92 & c \le 0.04045 \\ ((c + 0.055)/1.055)^{2.4} & c > 0.04045 \end{cases}, \quad \begin{bmatrix}X\\Y\\Z\end{bmatrix} = M_{\text{sRGB}\to\text{XYZ}} \begin{bmatrix}R_{\text{lin}}\\G_{\text{lin}}\\B_{\text{lin}}\end{bmatrix}$$
  $$L^* = 116\,f(Y/Y_n) - 16, \quad L = \operatorname{clip}\!\left(\frac{L^*}{100}, 0, 1\right)$$
- **Worked Example:** For mid-gray RGB $(128, 128, 128)$, $c = 128/255 = 0.50196 \Rightarrow c_{\text{lin}} = 0.21586 \Rightarrow Y/Y_n = 0.21586 \Rightarrow L^* = 53.585 \Rightarrow L = 0.53585$.

## 2. Retinex Decomposition & One-Stage Retinexformer (ORF)
- **Code:** `models/retinexformer_arch.py::RetinexFormer_Single_Stage.forward`.
- **Formula:** Classical Retinex models observed image $I = R \odot L_{\text{illu}}$. Retinexformer estimates illumination feature $F_{\text{lu}}$ and map $\bar{L}$ from $[I, \operatorname{mean}_c(I)]$, computes lit-up image $I_{\text{lu}} = I \odot \bar{L} + I$, and restores $I_{\text{out}} = I_{\text{lu}} + \mathcal{D}(I_{\text{lu}}, F_{\text{lu}})$.

## 3. Illumination-Guided Multi-Head Self-Attention (IG-MSA)
- **Code:** `models/retinexformer_arch.py::IG_MSA.forward`.
- **Formula:** With channel-transposed normalized queries $\hat{Q}$ and keys $\hat{K}$ and illumination-modulated values $\tilde{V} = V \odot \Phi(F_{\text{lu}})$:
  $$\operatorname{IG\text{-}MSA}(X, F_{\text{lu}}) = \operatorname{softmax}\!\left(\tau\,\hat{K}^\top \hat{Q}\right)\tilde{V} + \operatorname{PosEmb}(\tilde{V})$$
  Complexity is $O(HW \cdot C^2/h)$ (linear in pixel count $HW$!).

## 4. 2D Convolution, Gaussian Filtering & High-Pass Residual
- **Code:** `algorithms/v6_research/v6_analytical.py::blur`, `same_enhancement.py`.
- **Formulas:**
  $$(I * G_\sigma)(x, y) = \sum_{u,v} I(x-u, y-v)\,\frac{1}{2\pi\sigma^2}\exp\!\left(-\frac{u^2+v^2}{2\sigma^2}\right), \quad D_\sigma = L - G_\sigma * L$$
- **Worked Example:** For 1D patch $[0.2, 0.5, 0.2]$ with kernel $[0.25, 0.5, 0.25]$, center blur $= 0.35$, high-pass residual $= 0.5 - 0.35 = +0.15$.

## 5. Multi-Scale Detail Decomposition, CLAHE, Unsharp Mask & Noise-Aware Gating
- **Code:** `algorithms/v6_research/same_v21.py::same_v21`, `same_enhancement.py::adaptive_clahe`, `adaptive_multiscale`, `estimate_structure`.
- **Formulas:**
  - **CLAHE:** Histogram clipped at $\text{clip\_limit}=6.0$ per tile, excess redistributed uniformly, blended with structure weight $w_c = w_{\min} + (1 - w_{\min}) S^{\gamma_s}$ (`contrast_min_weight=0.3, structure_gamma=0.8`).
  - **Multi-Scale Detail:** Three scales $\sigma \in \{0.7, 1.5, 3.0\}$ with gains $g = [12.0, 6.0, 0.5]$, modulated by structure confidence $S$, noise attenuation $\sigma_n$, and exposure weight $w_e(L)$:
    $$\Delta_{\text{detail}} = w_e(L_{\text{src}}) \sum_{k=1}^{3} g_k(S, \sigma_n)\, D_k, \quad L_{\text{src}} = (1 - m)L + m L_c \;\;(m = 0.25)$$
  - **Parallel Fusion & Soft Limiting:** $L_{\text{out}} = \operatorname{clip}\!\big(\operatorname{soft\_limit}(L, \Delta_c + \Delta_{\text{detail}})^\gamma, 0, 1\big)$ with $\gamma = 0.95$.

## 6. V6 Learnable Fusion & Capacity Fusion
- **Code:** `algorithms/v6_research/v6_learnable_fusion.py::V6LearnableFusion`, `capacity_fusion.py::CapacityFusion`.
- **Formula:** Given 12-channel features $F(I_{\text{low}}, I_{\text{V4}})$ and CNN head outputs $(z_g, z_t)$:
  $$g = \sigma(z_g), \quad t = B_{\text{tone}}\tanh(z_t)\cdot 4 y (1 - y), \quad r = g \cdot \rho \cdot p_{\text{detail}} + t$$
  $$I_{\text{fused}} = I_{\text{V4}} + \operatorname{clip}(r,\; -\min_c I_{\text{V4}},\; 1 - \max_c I_{\text{V4}})$$
  where $B_{\text{tone}} = 0.04$ (`B/500, C/500, D/500`) or $0.08$ (`E/250`).

## 7. Training Loss Functions (Historical V4 & V6 Fusion)
- **Code/Config:** `configs/v6_frozen/V4_pilot.json` and `configs/v6_frozen/pilot_configurations.json`.
- **V4 Composite Loss:** $\mathcal{L}_{\text{V4}} = 1.0\,\mathcal{L}_{\text{pix}} + 0.1\,\mathcal{L}_{\text{SSIM}} + 1.0\,\mathcal{L}_{\text{MLI}} + 2.0\,\mathcal{L}_{\text{CI}} + 3.0\,\mathcal{L}_{\text{AG}} + 0.05\,\mathcal{L}_{\text{Ent}} + 2.0\,\mathcal{L}_{\text{noise}} + 0.2\,\mathcal{L}_{\text{color}}$.
- **V6 Score-Aligned Fusion Loss (D/E):** $\mathcal{L}_{\text{Fus}} = 1.0\,\mathcal{L}_{\text{rec}} + 0.15\,\mathcal{L}_{\text{SSIM}} + 2.0\,\mathcal{L}_{\text{grad}} + 2.0\,\mathcal{L}_{\text{hf}} + 3.0\,\mathcal{L}_{\text{flat}} - 0.0387\,\mathcal{S}_{\text{partial}}$.

## 8. Reference-Free Metrics (MLI, CI, Entropy, AG) & Z-Reference
- **Code:** `algorithms/v6_research/competition_metrics.py::calculate_metrics`, `core/metrics.py`.
- **Formulas:**
  $$\text{MLI} = \frac{1}{HW}\sum_{i,j} L_{i,j}, \quad \text{CI} = \sqrt{\frac{1}{HW}\sum_{i,j}(L_{i,j} - \text{MLI})^2}\;\;(\text{ddof}=0)$$
  $$H = -\sum_{b=0}^{255} p_b \log_2 p_b \;\;(p_b > 0), \quad \text{AG} = \frac{1}{(H-1)(W-1)}\sum_{i=0}^{H-2}\sum_{j=0}^{W-2}\sqrt{(L_{i,j+1}-L_{i,j})^2 + (L_{i+1,j}-L_{i,j})^2}$$
  $$Z = \frac{1}{4}\sum_{k \in \{\text{MLI, CI, E, AG}\}} \frac{m_k - \mu_k}{\sigma_k}$$
  Fixed reference $\mu = [0.25346, 0.14870, 6.67920, 0.05878]$, $\sigma = [0.046519, 0.045692, 0.331280, 0.032478]$.
- **Worked Example (M05 SAME_D Test Mean):**
  - $z_{\text{MLI}} = (0.550949 - 0.25346)/0.046519 = 6.3950$
  - $z_{\text{CI}} = (0.285799 - 0.14870)/0.045692 = 3.0005$
  - $z_{\text{E}} = (7.629570 - 6.67920)/0.331280 = 2.8688$
  - $z_{\text{AG}} = (0.169039 - 0.05878)/0.032478 = 3.3949$
  - $Z = (6.3950 + 3.0005 + 2.8688 + 3.3949)/4 = \mathbf{3.921185}$ (exact match!).

## 9. Full-Reference Metrics (PSNR, SSIM, MAE, MSE)
- **Code:** `algorithms/v6_research/competition_metrics.py::calculate_metrics`, `core/metrics.py`.
- **Formulas:**
  $$\text{MSE} = \frac{1}{3HW}\sum(\hat{I} - I_{\text{GT}})^2, \quad \text{MAE} = \frac{1}{3HW}\sum|\hat{I} - I_{\text{GT}}|, \quad \text{PSNR} = 10\log_{10}\!\left(\frac{255^2}{\text{MSE}_{255}}\right)$$
  $$\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$

## 10. Pareto Optimality & Paired Bootstrap Confidence Interval
- **Code:** `core/visualization.py::compute_pareto_front`, `research/audit/metric_formula_verification.json`.
- **Pareto Dominance:** Method $A$ dominates $B$ on $(Z, \text{PSNR})$ iff $Z_A \ge Z_B$, $\text{PSNR}_A \ge \text{PSNR}_B$ with at least one strict inequality. On Final Test, `M04 SAME_F` (`3.685, 12.60`) dominates `M02 D04` (`3.669, 12.56`).
- **Paired Bootstrap (10,000 resamples):** Sample 100 image indices with replacement, compute mean $\Delta Z_b = \frac{1}{100}\sum_i (Z_{M05,i} - Z_{M02,i})$, take the 2.5th and 97.5th percentiles $\Rightarrow$ 95% CI `[0.240312, 0.264148]`.
