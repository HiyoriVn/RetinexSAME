"""Workspace 3 — Architecture Explorer (Khám phá kiến trúc Retinexformer & SAME).

Every architectural block, tensor shape, and source-code reference is verified directly
against `models/retinexformer_arch.py` (official MIT-licensed Retinexformer by Yuanhao Cai)
and supports live PyTorch forward-hook shape probing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsTextItem,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from core.pipeline import PipelineResult
from models.retinexformer_adapter import RetinexformerAdapter


@dataclass(frozen=True)
class ArchBlockSpec:
    block_id: str
    title: str
    category: str  # "exact" or "conceptual"
    x: int
    y: int
    w: int
    h: int
    color: str
    hook_key: Optional[str]
    purpose: str
    input_desc: str
    output_desc: str
    tensor_dims: str
    math_ops: str
    source_ref: str
    why_needed: str


ARCH_BLOCKS: List[ArchBlockSpec] = [
    ArchBlockSpec(
        block_id="input",
        title="Input Image I\n[B, 3, H, W]",
        category="exact",
        x=20, y=130, w=130, h=64, color="#1e3a5f",
        hook_key=None,
        purpose="Ảnh thiếu sáng RGB chuẩn hóa về miền [0, 1], tự động đệm (reflect pad) cho H, W chia hết cho 4.",
        input_desc="Ảnh RGB uint8/float32 từ người dùng.",
        output_desc="Tensor I ∈ R^(B×3×H_pad×W_pad).",
        tensor_dims="[B, 3, H, W] (với H, W chia hết cho 4 vì U-Net có level=2).",
        math_ops="I = float32(RGB) / 255.0; ReflectPad(bottom, right) sao cho H%4=0, W%4=0.",
        source_ref="core/image_io.py (pad_to_multiple, numpy_rgb_to_tensor)",
        why_needed="2 tầng downsampling stride=2 trong Denoiser yêu cầu kích thước không gian chia hết cho 4 để phép skip-connection khớp chính xác.",
    ),
    ArchBlockSpec(
        block_id="orf",
        title="ORF (Single Stage)\nI_lu = I ⊙ L̄ + I",
        category="exact",
        x=180, y=30, w=180, h=64, color="#1d4ed8",
        hook_key="RetinexFormer.body[0] (ORF)",
        purpose="One-stage Retinex-based Framework (ORF): ước lượng bản đồ sáng sơ bộ rồi nhân dư để làm sáng ảnh trước khi khử nhiễu/phục hồi.",
        input_desc="Tensor ảnh thiếu sáng I [B, 3, H, W].",
        output_desc="Ảnh sáng sơ bộ I_lu [B, 3, H, W] + đặc trưng chiếu sáng illu_fea [B, 40, H, W].",
        tensor_dims="Input: [B, 3, H, W] → Output: [B, 3, H, W].",
        math_ops="illu_fea, L̄ = Illumination_Estimator(I)\nI_lu = I ⊙ L̄ + I\nÎ = Denoiser(I_lu, illu_fea)",
        source_ref="models/retinexformer_arch.py:324-340 (RetinexFormer_Single_Stage.forward)",
        why_needed="Thay thế quy trình 2 giai đoạn phức tạp bằng 1 giai đoạn end-to-end; phép cộng dư (+ I) giúp ổn định gradient và tránh làm tối ảnh khi khởi tạo.",
    ),
    ArchBlockSpec(
        block_id="estimator",
        title="Illumination Estimator\n4→40 (g=4)→3",
        category="exact",
        x=180, y=130, w=180, h=70, color="#0f766e",
        hook_key="Illumination_Estimator",
        purpose="Ước lượng đồng thời đặc trưng chiếu sáng (illu_fea) và bản đồ điều chỉnh sáng 3 kênh (illu_map).",
        input_desc="I [B, 3, H, W] ghép với trung bình theo kênh mean_c [B, 1, H, W] → [B, 4, H, W].",
        output_desc="illu_fea [B, 40, H, W] và illu_map [B, 3, H, W].",
        tensor_dims="[B, 4, H, W] → conv1 → [B, 40, H, W] → depth_conv(k=5, groups=4) → [B, 40, H, W] → conv2 → [B, 3, H, W].",
        math_ops="mean_c = mean_C(I); x0 = concat([I, mean_c], dim=1)\nx1 = Conv1x1(4→40)(x0)\nillu_fea = Conv5x5(40→40, pad=2, groups=4)(x1)\nillu_map = Conv1x1(40→3)(illu_fea)",
        source_ref="models/retinexformer_arch.py:95-121 (Illumination_Estimator) — Lưu ý groups=4 theo mã nguồn gốc!",
        why_needed="Bản đồ chiếu sáng có trường tiếp nhận rộng (kernel 5×5) cung cấp tiên nghiệm độ sáng giúp dẫn hướng cơ chế Attention ở các vùng tối/sáng khác nhau.",
    ),
    ArchBlockSpec(
        block_id="embedding",
        title="Denoiser Embedding\nConv3×3 (3→40)",
        category="exact",
        x=395, y=130, w=155, h=64, color="#334155",
        hook_key="Denoiser.embedding",
        purpose="Chiếu ảnh I_lu từ không gian RGB 3 kênh sang không gian đặc trưng n_feat=40.",
        input_desc="I_lu [B, 3, H, W].",
        output_desc="fea [B, 40, H, W].",
        tensor_dims="[B, 3, H, W] → [B, 40, H, W].",
        math_ops="fea = Conv2d(3, 40, kernel_size=3, stride=1, padding=1, bias=False)(I_lu)",
        source_ref="models/retinexformer_arch.py:240, 295 (Denoiser.embedding)",
        why_needed="Trích xuất biểu diễn đặc trưng cục bộ ban đầu trước khi đi vào các khối Transformer IGAB.",
    ),
    ArchBlockSpec(
        block_id="enc0",
        title="Encoder L0\nIGAB(1) + Down(40→80)",
        category="exact",
        x=580, y=50, w=175, h=68, color="#4338ca",
        hook_key="Denoiser.encoder[0].IGAB",
        purpose="Xử lý đặc trưng ở độ phân giải gốc (H, W) với 1 khối IGAB (1 head, dim_head=40), sau đó giảm độ phân giải H/2, W/2.",
        input_desc="fea [B, 40, H, W], illu_fea [B, 40, H, W].",
        output_desc="Skip fea_enc[0] [B, 40, H, W]; Downsampled fea & illu_fea [B, 80, H/2, W/2].",
        tensor_dims="IGAB: [B, 40, H, W] → Down: Conv2d(40→80, k=4, s=2, p=1) → [B, 80, H/2, W/2].",
        math_ops="fea = IGAB(fea, illu_fea); fea_down = Conv4x4_s2(fea); illu_down = Conv4x4_s2(illu_fea)",
        source_ref="models/retinexformer_arch.py:245-252, 300-305 (Denoiser.encoder_layers[0])",
        why_needed="Bảo toàn chi tiết tần số cao qua skip connection đồng thời nén không gian để mở rộng trường tiếp nhận.",
    ),
    ArchBlockSpec(
        block_id="enc1",
        title="Encoder L1\nIGAB(2) + Down(80→160)",
        category="exact",
        x=580, y=140, w=175, h=68, color="#4338ca",
        hook_key="Denoiser.encoder[1].IGAB",
        purpose="Xử lý đặc trưng ở độ phân giải H/2×W/2 với 2 khối IGAB (2 heads, dim=80), rồi giảm xuống H/4×W/4 (160 kênh).",
        input_desc="fea [B, 80, H/2, W/2], illu_fea [B, 80, H/2, W/2].",
        output_desc="Skip fea_enc[1] [B, 80, H/2, W/2]; Downsampled [B, 160, H/4, W/4].",
        tensor_dims="IGAB: [B, 80, H/2, W/2] → Down: Conv2d(80→160, k=4, s=2, p=1) → [B, 160, H/4, W/4].",
        math_ops="fea = IGAB(dim=80, heads=2, blocks=2)(fea, illu_fea)\nfea_down = Conv4x4_s2(fea)",
        source_ref="models/retinexformer_arch.py:245-252, 300-305 (Denoiser.encoder_layers[1])",
        why_needed="Học ngữ cảnh cấu trúc trung bình và nén nhiễu ở tỷ lệ H/2.",
    ),
    ArchBlockSpec(
        block_id="bottleneck",
        title="Bottleneck (IGT)\nIGAB(2) [B,160,H/4,W/4]",
        category="exact",
        x=580, y=235, w=175, h=68, color="#7e22ce",
        hook_key="Denoiser.bottleneck (IGAB)",
        purpose="Nút cổ chai sâu nhất với 2 khối IGAB (dim=160, heads=4, dim_head=40) thực hiện tương tác ngữ cảnh toàn cục.",
        input_desc="fea [B, 160, H/4, W/4], illu_fea [B, 160, H/4, W/4].",
        output_desc="fea [B, 160, H/4, W/4].",
        tensor_dims="[B, 160, H/4, W/4] → [B, 160, H/4, W/4].",
        math_ops="2 × [x = IG_MSA(x, illu) + x; x = PreNorm(FFN)(x) + x]",
        source_ref="models/retinexformer_arch.py:255-256, 308 (Denoiser.bottleneck)",
        why_needed="Khử nhiễu và đồng bộ màu sắc/ánh sáng tầm xa ở chi phí tính toán thấp (1/16 số điểm ảnh).",
    ),
    ArchBlockSpec(
        block_id="igmsa",
        title="Chi tiết IG_MSA & FFN\nChannel Attention + PosEmb",
        category="exact",
        x=395, y=235, w=165, h=68, color="#be123c",
        hook_key=None,
        purpose="Illumination-Guided Multi-head Self-Attention (IG_MSA) + PreNorm FeedForward (FFN) bên trong mỗi khối IGAB.",
        input_desc="x_in [B, H, W, C], illu_fea_trans [B, H, W, C].",
        output_desc="out [B, H, W, C].",
        tensor_dims="Q, K, V: [B, heads, d, HW]; Attention matrix A = K·Q^T ∈ R^(B×heads×d×d) (độ phức tạp tuyến tính theo HW!).",
        math_ops="V_mod = V ⊙ illu_attn\nQ̂ = L2Norm(Q), K̂ = L2Norm(K)\nA = softmax((K̂ · Q̂^T) · rescale)\nout_c = Proj(A · V_mod)\nout_p = DWConv3×3(GELU(DWConv3×3(V)))\nout = out_c + out_p\nFFN: Conv1×1(C→4C)→GELU→DWConv3×3→GELU→Conv1×1(4C→C)",
        source_ref="models/retinexformer_arch.py:125-230 (IG_MSA, FeedForward, IGAB)",
        why_needed="Attention theo chiều kênh (d×d thay vì HW×HW) giảm độ phức tạp từ O((HW)²) xuống O(HW·d²), cho phép xử lý ảnh độ phân giải cao; nhân V⊙illu_attn điều biến thông tin theo vùng sáng/tối.",
    ),
    ArchBlockSpec(
        block_id="dec",
        title="Decoder L1 & L0\nUp + Skip Concat + 1×1 + IGAB",
        category="exact",
        x=785, y=140, w=185, h=70, color="#0369a1",
        hook_key="Denoiser.decoder[1].IGAB",
        purpose="Phục hồi dần độ phân giải từ H/4 → H/2 → H qua ConvTranspose2d(k=2,s=2), nối skip connection, trộn Conv1×1 và tinh chỉnh bằng IGAB.",
        input_desc="Đặc trưng từ bottleneck + các đặc trưng skip (fea_enc[1], fea_enc[0]) và illu_fea tương ứng.",
        output_desc="fea [B, 40, H, W].",
        tensor_dims="[B,160,H/4,W/4] → Up→[B,80,H/2,W/2] → Cat→[B,160] → 1×1→[B,80] → IGAB(2) → Up→[B,40,H,W] → Cat→[B,80] → 1×1→[B,40] → IGAB(1).",
        math_ops="fea = ConvTranspose2d(fea); fea = Conv1x1(concat([fea, fea_skip])); fea = IGAB(fea, illu_skip)",
        source_ref="models/retinexformer_arch.py:259-269, 311-316 (Denoiser.decoder_layers)",
        why_needed="Kết hợp ngữ cảnh toàn cục từ bottleneck với chi tiết biên sắc nét từ encoder.",
    ),
    ArchBlockSpec(
        block_id="mapping",
        title="Output Mapping\nConv3×3 (40→3) + Residual",
        category="exact",
        x=785, y=45, w=185, h=64, color="#15803d",
        hook_key="Denoiser.mapping",
        purpose="Chiếu đặc trưng 40 kênh về 3 kênh RGB và cộng dư với ảnh sáng sơ bộ I_lu.",
        input_desc="fea [B, 40, H, W] và I_lu [B, 3, H, W].",
        output_desc="Đầu ra Backbone Î_backbone [B, 3, H, W] (sau đó cắt bỏ padding và kẹp [0,1]).",
        tensor_dims="[B, 40, H, W] → Conv2d(40→3, k=3, p=1) → [B, 3, H, W] + I_lu.",
        math_ops="Î_backbone = Conv3x3(fea) + I_lu",
        source_ref="models/retinexformer_arch.py:272, 319 (Denoiser.mapping)",
        why_needed="Học phần dư khử nhiễu/chỉnh màu thay vì tái tạo lại toàn bộ ảnh từ đầu.",
    ),
    ArchBlockSpec(
        block_id="same",
        title="SAME V2.1 D04 (Post)\nParallel CLAHE + Multiscale",
        category="conceptual",
        x=785, y=235, w=185, h=68, color="#b45309",
        hook_key=None,
        purpose="Structure-Aware Multiscale Enhancement (D04): cải thiện độ tương phản cục bộ (CLAHE clip=6) và tăng cường chi tiết đa tỷ lệ có cổng độ tin cậy cấu trúc, trộn song song (detail_mix=0.25, gamma=0.95, alpha=1.0) + giới hạn sáng mềm.",
        input_desc="Ảnh đầu ra Backbone Î_backbone [H, W, 3] (RGB [0, 1]).",
        output_desc="Ảnh tăng cường cuối cùng Î_final [H, W, 3] + các bản đồ trung gian.",
        tensor_dims="Xử lý trên kênh độ sáng L (CIE Lab) kích thước [H, W], giữ ổn định kênh màu (a, b).",
        math_ops="L_clahe = CLAHE(L, clip=6, tile=8×8)\nD_raw = (12·D_fine + 6·D_med + 0.5·D_coarse) / norm\nL_detail = L + C_struct ⊙ D_raw\nL_fused = (1 - 0.25)·L_clahe + 0.25·L_detail  (parallel)\nL_out = SoftLimit((L_fused)^0.95)",
        source_ref="algorithms/same_adapter.py (Reference Prototype — chờ đối chiếu mã nguồn SAME gốc của nghiên cứu)",
        why_needed="Retinexformer khử nhiễu tốt nhưng có thể hơi mềm/thiếu tương phản cục bộ theo chỉ số AG, CI, Entropy; SAME bổ sung độ sắc nét có kiểm soát nhiễu.",
    ),
]

ARCH_EDGES = [
    ("input", "orf"),
    ("input", "estimator"),
    ("estimator", "orf"),
    ("orf", "embedding"),
    ("embedding", "enc0"),
    ("enc0", "enc1"),
    ("enc1", "bottleneck"),
    ("bottleneck", "dec"),
    ("dec", "mapping"),
    ("mapping", "same"),
    ("enc0", "dec"),
]


class _ClickableBlockItem(QGraphicsRectItem):
    def __init__(self, spec: ArchBlockSpec, on_click) -> None:
        super().__init__(QRectF(spec.x, spec.y, spec.w, spec.h))
        self.spec = spec
        self._on_click = on_click
        self.setBrush(QBrush(QColor(spec.color)))
        pen = QPen(QColor("#cbd5e1"), 1.6)
        if spec.category == "conceptual":
            pen.setStyle(Qt.PenStyle.DashLine)
        self.setPen(pen)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        super().paint(painter, option, widget)
        painter.setPen(QColor("#f8fafc"))
        font = QFont("DejaVu Sans", 8)
        font.setBold(True)
        painter.setFont(font)
        text_rect = self.rect().adjusted(6, 4, -6, -4)
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            self.spec.title,
        )

    def mousePressEvent(self, event) -> None:
        self._on_click(self.spec)
        super().mousePressEvent(event)


class ArchitectureWorkspace(QWidget):
    """Interactive Retinexformer + SAME architecture explorer with live PyTorch forward hooks."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._hook_shapes: Dict[str, Dict[str, Any]] = {}
        self._selected_spec: ArchBlockSpec = ARCH_BLOCKS[1]
        self._build_ui()
        self._show_block_details(self._selected_spec)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        bar = QHBoxLayout()
        lbl_legend = QLabel(
            "Viền liền: Sơ đồ triển khai chính xác (xác minh từ models/retinexformer_arch.py)  |  "
            "Viền nét đứt: Sơ đồ khái niệm / Reference Prototype (SAME V2.1 D04)"
        )
        lbl_legend.setObjectName("InfoBanner")
        bar.addWidget(lbl_legend, 1)

        bar.addWidget(QLabel("H:"))
        self.spn_h = QSpinBox()
        self.spn_h.setRange(16, 1024)
        self.spn_h.setValue(256)
        self.spn_h.setSingleStep(4)
        bar.addWidget(self.spn_h)

        bar.addWidget(QLabel("W:"))
        self.spn_w = QSpinBox()
        self.spn_w.setRange(16, 1024)
        self.spn_w.setValue(256)
        self.spn_w.setSingleStep(4)
        bar.addWidget(self.spn_w)

        self.btn_probe = QPushButton("Đo Tensor thực tế (Forward Hooks)")
        self.btn_probe.setObjectName("PrimaryButton")
        self.btn_probe.clicked.connect(self.run_live_shape_probe)
        bar.addWidget(self.btn_probe)
        layout.addLayout(bar)

        splitter = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(splitter, 1)

        # Interactive diagram canvas
        self.scene = QGraphicsScene(self)
        self.view = QGraphicsView(self.scene)
        self.view.setRenderHints(QPainter.RenderHint.Antialiasing)
        self.view.setBackgroundBrush(QColor("#0f1216"))
        self._draw_diagram()
        splitter.addWidget(self.view)

        # Details browser
        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(False)
        splitter.addWidget(self.details)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

    def _draw_diagram(self) -> None:
        self.scene.clear()
        spec_map = {b.block_id: b for b in ARCH_BLOCKS}

        # Draw connecting lines
        edge_pen = QPen(QColor("#64748b"), 1.6)
        for src_id, dst_id in ARCH_EDGES:
            s = spec_map[src_id]
            d = spec_map[dst_id]
            self.scene.addLine(
                s.x + s.w / 2,
                s.y + s.h / 2,
                d.x + d.w / 2,
                d.y + d.h / 2,
                edge_pen,
            )

        for spec in ARCH_BLOCKS:
            item = _ClickableBlockItem(spec, self._show_block_details)
            self.scene.addItem(item)

        self.scene.setSceneRect(0, 0, 1000, 340)

    def update_hook_shapes(self, result: PipelineResult) -> None:
        if result.hook_shapes:
            self._hook_shapes = dict(result.hook_shapes)
            self._show_block_details(self._selected_spec)

    def run_live_shape_probe(self) -> None:
        h = self.spn_h.value()
        w = self.spn_w.value()
        adapter = RetinexformerAdapter(
            model_id="arch_probe",
            arch_params={"in_channels": 3, "out_channels": 3, "n_feat": 40, "stage": 1, "num_blocks": [1, 2, 2]},
            allow_untrained=True,
        )
        dummy = np.zeros((h, w, 3), dtype=np.float32)
        res = adapter.infer(dummy, device_preference="cpu", capture_hooks=True)
        self._hook_shapes = res.hook_shapes
        self._show_block_details(self._selected_spec)

    def _show_block_details(self, spec: ArchBlockSpec) -> None:
        self._selected_spec = spec
        badge = (
            "<span style='color:#86efac;'>[SƠ ĐỒ TRIỂN KHAI CHÍNH XÁC — VERIFIED]</span>"
            if spec.category == "exact"
            else "<span style='color:#fde68a;'>[SƠ ĐỒ KHÁI NIỆM / REFERENCE PROTOTYPE]</span>"
        )
        hook_html = "<i>Chưa chạy forward hook (nhấn 'Đo Tensor thực tế' hoặc chạy suy luận).</i>"
        if spec.hook_key and spec.hook_key in self._hook_shapes:
            hk = self._hook_shapes[spec.hook_key]
            hook_html = f"<code>Input: {hk['input']} &nbsp;→&nbsp; Output: {hk['output']}</code>"
        elif spec.hook_key is None:
            hook_html = "<i>Khối không gắn hook trực tiếp (xem công thức kích thước bên trên).</i>"

        html = f"""
        <div style="font-family: 'Segoe UI', sans-serif; color: #e2e8f0; line-height: 1.5;">
          <h3 style="margin:0 0 4px 0; color:#93c5fd;">{spec.title.replace(chr(10), ' — ')} &nbsp; {badge}</h3>
          <table cellspacing="4" cellpadding="4" width="100%">
            <tr><td width="190"><b>1. Mục đích (Purpose):</b></td><td>{spec.purpose}</td></tr>
            <tr><td><b>2. Đầu vào (Input):</b></td><td>{spec.input_desc}</td></tr>
            <tr><td><b>3. Đầu ra (Output):</b></td><td>{spec.output_desc}</td></tr>
            <tr><td><b>4. Kích thước Tensor:</b></td><td>{spec.tensor_dims}<br/><b>Runtime Hook:</b> {hook_html}</td></tr>
            <tr><td><b>5. Phép toán (Math):</b></td><td><pre style="background:#0f1216; padding:6px; color:#cbd5e1;">{spec.math_ops}</pre></td></tr>
            <tr><td><b>6. Vị trí mã nguồn:</b></td><td><code>{spec.source_ref}</code></td></tr>
            <tr><td><b>7. Tại sao cần thiết:</b></td><td>{spec.why_needed}</td></tr>
          </table>
        </div>
        """
        self.details.setHtml(html)
