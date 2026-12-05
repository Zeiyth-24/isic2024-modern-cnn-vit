from __future__ import annotations

import logging
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("workflow_gif_generator")

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = WORKSPACE_DIR / "results" / "figures"
WEB_WORKFLOWS_DIR = WORKSPACE_DIR / "web" / "assets" / "workflows"

WIDTH = 1280
HEIGHT = 720
FPS = 15

# Clinical daylight palette (matches web UI and light presentation slides)
BG_CANVAS = (248, 247, 244)
BG_CARD = (255, 255, 255)
BG_SUBTLE = (239, 237, 231)
BG_TEAL_TINT = (230, 243, 243)
BG_AMBER_TINT = (253, 241, 214)
BORDER_MUTED = (214, 211, 205)
BORDER_TEAL = (15, 106, 110)
INK_PRIMARY = (24, 26, 27)
INK_SECONDARY = (74, 80, 86)
INK_WHITE = (255, 255, 255)
ACCENT_TEAL = (15, 106, 110)
ACCENT_TEAL_LIGHT = (29, 143, 148)
ACCENT_AMBER = (163, 98, 12)
ACCENT_CORAL = (184, 52, 58)


@dataclass(frozen=True)
class FontSet:
    title: ImageFont.FreeTypeFont | ImageFont.ImageFont
    subtitle: ImageFont.FreeTypeFont | ImageFont.ImageFont
    heading: ImageFont.FreeTypeFont | ImageFont.ImageFont
    body: ImageFont.FreeTypeFont | ImageFont.ImageFont
    small: ImageFont.FreeTypeFont | ImageFont.ImageFont
    mono: ImageFont.FreeTypeFont | ImageFont.ImageFont


def load_fonts() -> FontSet:
    regular_candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/System/Library/Fonts/Helvetica.ttc"),
    ]
    bold_candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        Path("/System/Library/Fonts/HelveticaNeue.ttc"),
    ]
    mono_candidates = [
        Path("/System/Library/Fonts/Supplemental/Courier New Bold.ttf"),
        Path("/System/Library/Fonts/Menlo.ttc"),
    ]

    reg_path = next((p for p in regular_candidates if p.exists()), None)
    bold_path = next((p for p in bold_candidates if p.exists()), reg_path)
    mono_path = next((p for p in mono_candidates if p.exists()), reg_path)

    def make_font(path: Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        if path is not None:
            return ImageFont.truetype(str(path), size=size)
        return ImageFont.load_default()

    return FontSet(
        title=make_font(bold_path, 30),
        subtitle=make_font(reg_path, 17),
        heading=make_font(bold_path, 19),
        body=make_font(reg_path, 15),
        small=make_font(reg_path, 13),
        mono=make_font(mono_path, 14),
    )


def draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    max_width: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
    line_spacing: int = 5,
) -> int:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)

    x, y = xy
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        bbox = draw.textbbox((0, 0), line, font=font)
        y += (bbox[3] - bbox[1]) + line_spacing
    return y


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    width: int = 3,
    pulse_t: float | None = None,
) -> None:
    x0, y0 = start
    x1, y1 = end
    draw.line([(x0, y0), (x1 - 8, y1)], fill=color, width=width)
    head = [(x1, y1), (x1 - 11, y1 - 6), (x1 - 11, y1 + 6)]
    draw.polygon(head, fill=color)
    if pulse_t is not None:
        px = int(x0 + (x1 - 12 - x0) * pulse_t)
        py = int(y0 + (y1 - y0) * pulse_t)
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=ACCENT_TEAL_LIGHT, outline=INK_WHITE, width=1)


def create_synthetic_lesion_patch(size: int = 128) -> np.ndarray:
    """Create a deterministic dermoscopy-like skin + pigmented lesion patch."""
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size * 0.52, size * 0.48
    dx = (xx - cx) / (size * 0.23)
    dy = (yy - cy) / (size * 0.19)
    angle = np.arctan2(dy, dx)
    wobble = 1.0 + 0.14 * np.sin(3.0 * angle + 0.5) + 0.08 * np.cos(5.0 * angle)
    dist = np.sqrt(dx**2 + dy**2) / wobble

    # Skin base tone
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[:, :, 0] = 224.0
    img[:, :, 1] = 186.0
    img[:, :, 2] = 162.0

    # Subtle skin texture
    texture = 4.5 * np.sin(xx * 0.35) * np.cos(yy * 0.35)
    img += texture[:, :, None]

    # Pigmented lesion mask
    lesion_mask = np.clip(1.0 - (dist - 0.72) * 3.8, 0.0, 1.0)
    dark_core = np.clip(1.0 - (dist - 0.25) * 2.2, 0.0, 1.0)
    img[:, :, 0] = img[:, :, 0] * (1.0 - lesion_mask) + (118.0 - 42.0 * dark_core) * lesion_mask
    img[:, :, 1] = img[:, :, 1] * (1.0 - lesion_mask) + (74.0 - 32.0 * dark_core) * lesion_mask
    img[:, :, 2] = img[:, :, 2] * (1.0 - lesion_mask) + (58.0 - 24.0 * dark_core) * lesion_mask

    return np.clip(img, 0, 255).astype(np.uint8)


def create_benign_lesion_patch(size: int = 84) -> np.ndarray:
    """Create a calm, uniform benign mole patch for visual contrast in multi-lesion cards."""
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size * 0.50, size * 0.50
    dist = np.sqrt(((xx - cx) / (size * 0.17)) ** 2 + ((yy - cy) / (size * 0.16)) ** 2)

    img = np.zeros((size, size, 3), dtype=np.float32)
    img[:, :, 0] = 224.0
    img[:, :, 1] = 186.0
    img[:, :, 2] = 162.0

    lesion_mask = np.clip(1.0 - (dist - 0.80) * 4.5, 0.0, 1.0)
    img[:, :, 0] = img[:, :, 0] * (1.0 - lesion_mask) + 162.0 * lesion_mask
    img[:, :, 1] = img[:, :, 1] * (1.0 - lesion_mask) + 114.0 * lesion_mask
    img[:, :, 2] = img[:, :, 2] * (1.0 - lesion_mask) + 92.0 * lesion_mask
    return np.clip(img, 0, 255).astype(np.uint8)


def overlay_heatmap(base_rgb: np.ndarray, mode: str, alpha: float = 0.5) -> Image.Image:
    h, w, _ = base_rgb.shape
    yy, xx = np.mgrid[0:h, 0:w]
    if mode == "cnn_local":
        # Tight focus on lesion border
        heat = np.exp(-(((xx - w * 0.50) ** 2) / (2 * (w * 0.16) ** 2) + ((yy - h * 0.48) ** 2) / (2 * (h * 0.14) ** 2)))
    else:
        # Global lesion + surrounding skin reference patches
        center = np.exp(-(((xx - w * 0.52) ** 2 + (yy - h * 0.48) ** 2) / (2 * (w * 0.20) ** 2)))
        ctx_a = 0.45 * np.exp(-(((xx - w * 0.18) ** 2 + (yy - h * 0.22) ** 2) / (2 * (w * 0.14) ** 2)))
        ctx_b = 0.40 * np.exp(-(((xx - w * 0.82) ** 2 + (yy - h * 0.78) ** 2) / (2 * (w * 0.15) ** 2)))
        heat = np.clip(center + ctx_a + ctx_b, 0.0, 1.0)

    heat_rgb = np.zeros_like(base_rgb, dtype=np.float32)
    heat_rgb[:, :, 0] = np.clip(heat * 2.0, 0.0, 1.0) * 235.0
    heat_rgb[:, :, 1] = np.clip(1.6 * (1.0 - np.abs(heat - 0.55) * 2.0), 0.0, 1.0) * 185.0
    heat_rgb[:, :, 2] = np.clip((1.0 - heat) * 1.4, 0.0, 1.0) * 165.0

    blended = base_rgb.astype(np.float32) * (1.0 - alpha) + heat_rgb * alpha
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def encode_frames_to_gif_and_webp(
    frames: list[Image.Image],
    gif_path: Path,
    webp_path: Path,
) -> None:
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    webp_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Animated WebP via Pillow
    duration_ms = round(1000 / FPS)
    frames[0].save(
        webp_path,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        quality=82,
        method=4,
    )

    # 2. High-quality palette-optimized GIF via ffmpeg 2-pass
    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for idx, frame in enumerate(frames):
            frame.save(tmp_dir / f"frame_{idx:04d}.png", format="PNG")

        palette_path = tmp_dir / "palette.png"
        input_pattern = str(tmp_dir / "frame_%04d.png")

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                str(FPS),
                "-i",
                input_pattern,
                "-vf",
                "palettegen=max_colors=128:stats_mode=diff",
                str(palette_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                str(FPS),
                "-i",
                input_pattern,
                "-i",
                str(palette_path),
                "-lavfi",
                "paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
                "-loop",
                "0",
                str(gif_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def build_end2end_workflow_frames(fonts: FontSet) -> list[Image.Image]:
    total_frames = 96  # 6.4 seconds at 15 fps
    frames: list[Image.Image] = []

    stages = [
        {
            "num": "01",
            "title": "Data & Split Bebas Bocor",
            "tag": "401.059 Gambar | 1.042 Pasien",
            "bullets": [
                "Extreme imbalance: 0,098% ganas",
                "StratifiedGroupKFold per patient_id",
                "0% patient overlap di semua 5 fold",
                "Buang 10 kolom pasca-diagnosis",
            ],
            "metric": "Baseline acak: pAUC = 0,020",
        },
        {
            "num": "02",
            "title": "3-Family Vision OOF + TTA",
            "tag": "5 Fold Penuh (15 Model)",
            "bullets": [
                "ConvNeXt-Small (224px CNN modern)",
                "EVA02-Small (336px ViT + RoPE)",
                "EfficientNetV2-S (300px Fused-MBConv)",
                "HNM Sampler + EMA + 8x Dihedral TTA",
            ],
            "metric": "Image-Only OOF: pAUC ~0,155 - 0,170",
        },
        {
            "num": "03",
            "title": "Ugly Duckling + GBDT",
            "tag": "Multimodal Pasien-Relatif",
            "bullets": [
                "Gabung Vision Logits + Metadata",
                "Z-score & Rank tiap lesi per pasien",
                "LightGBM + CatBoost + XGBoost",
                "Nested OOF Rank Meta-Ensemble",
            ],
            "metric": "Multimodal: pAUC ~0,175 - 0,188",
        },
        {
            "num": "04",
            "title": "Audit Klinis & XAI",
            "tag": "Siap Triage & Deployment",
            "bullets": [
                "OOF Isotonic / Prior-Odds Calibration",
                "Grad-CAM vs ViT Attention + SHAP",
                "Slice Fairness (usia, lokasi, ukuran)",
                "Tabel Triage: NNR @ TPR 80%/90%",
            ],
            "metric": "Beban rujukan & transparansi terukur",
        },
    ]

    pauc_steps = [
        ("Random Guess", 0.020),
        ("Fold 0 Single CNN", 0.148),
        ("5-Fold Vision + 8x TTA", 0.165),
        ("Multimodal Ugly Duckling", 0.184),
    ]

    card_w = 278
    card_h = 395
    gap = 28
    start_x = 42
    top_y = 128

    for f_idx in range(total_frames):
        active_stage = (f_idx * 4) // total_frames
        local_t = ((f_idx * 4) % total_frames) / float(total_frames)
        pulse_t = (f_idx % 16) / 15.0

        img = Image.new("RGB", (WIDTH, HEIGHT), BG_CANVAS)
        draw = ImageDraw.Draw(img)

        # Header
        draw.text(
            (42, 30),
            "Alur Kerja End-to-End ISIC 2024: Visi 5-Fold + Multimodal Ugly Duckling",
            font=fonts.title,
            fill=INK_PRIMARY,
        )
        draw.text(
            (42, 70),
            "Pipeline 3 tahap dari pemisahan data bebas bocor hingga keputusan triage klinis yang terkalibrasi",
            font=fonts.subtitle,
            fill=INK_SECONDARY,
        )

        # 4 Stage Cards
        for s_idx, stage in enumerate(stages):
            cx = start_x + s_idx * (card_w + gap)
            is_active = s_idx == active_stage
            is_done = s_idx < active_stage

            card_bg = BG_CARD
            border_col = BORDER_TEAL if is_active else (ACCENT_TEAL_LIGHT if is_done else BORDER_MUTED)
            border_w = 3 if is_active else 2

            draw.rounded_rectangle(
                (cx, top_y, cx + card_w, top_y + card_h),
                radius=12,
                fill=card_bg,
                outline=border_col,
                width=border_w,
            )

            # Top header bar inside card
            header_bg = ACCENT_TEAL if is_active else (BG_TEAL_TINT if is_done else BG_SUBTLE)
            num_fg = INK_WHITE if is_active else ACCENT_TEAL
            draw.rounded_rectangle(
                (cx + 14, top_y + 14, cx + 54, top_y + 46),
                radius=8,
                fill=header_bg,
            )
            draw.text((cx + 23, top_y + 21), stage["num"], font=fonts.heading, fill=num_fg)

            status_txt = "AKTIF" if is_active else ("SELESAI" if is_done else "TAHAP")
            status_col = ACCENT_TEAL if (is_active or is_done) else INK_SECONDARY
            draw.text((cx + 68, top_y + 22), status_txt, font=fonts.mono, fill=status_col)

            # Title & tag
            title_end_y = draw_wrapped_text(
                draw, stage["title"], (cx + 16, top_y + 62), card_w - 32, fonts.heading, INK_PRIMARY
            )
            draw.text((cx + 16, title_end_y + 4), stage["tag"], font=fonts.mono, fill=ACCENT_TEAL)

            draw.line(
                [(cx + 16, title_end_y + 30), (cx + card_w - 16, title_end_y + 30)],
                fill=BORDER_MUTED,
                width=1,
            )

            # Bullet points
            by = title_end_y + 44
            for bullet in stage["bullets"]:
                dot_col = ACCENT_TEAL if is_active else INK_SECONDARY
                draw.ellipse((cx + 18, by + 5, cx + 25, by + 12), fill=dot_col)
                by = draw_wrapped_text(
                    draw, bullet, (cx + 34, by), card_w - 50, fonts.body, INK_PRIMARY, line_spacing=4
                ) + 8

            # Bottom metric pill inside card
            pill_bg = BG_TEAL_TINT if is_active else BG_SUBTLE
            draw.rounded_rectangle(
                (cx + 14, top_y + card_h - 52, cx + card_w - 14, top_y + card_h - 14),
                radius=8,
                fill=pill_bg,
                outline=BORDER_TEAL if is_active else BORDER_MUTED,
                width=1,
            )
            draw.text(
                (cx + 22, top_y + card_h - 40),
                stage["metric"],
                font=fonts.small,
                fill=ACCENT_TEAL if is_active else INK_SECONDARY,
            )

            # Connector arrow to next stage
            if s_idx < 3:
                ax0 = cx + card_w + 3
                ax1 = cx + card_w + gap - 3
                ay = top_y + card_h // 2
                arrow_col = ACCENT_TEAL if s_idx <= active_stage else BORDER_MUTED
                show_pulse = pulse_t if s_idx == active_stage else None
                draw_arrow(draw, (ax0, ay), (ax1, ay), color=arrow_col, width=3, pulse_t=show_pulse)

        # Bottom panel: pAUC Progression Bar
        panel_y = 550
        draw.rounded_rectangle(
            (42, panel_y, WIDTH - 42, HEIGHT - 28),
            radius=12,
            fill=BG_CARD,
            outline=BORDER_MUTED,
            width=2,
        )
        draw.text(
            (62, panel_y + 14),
            "Progresi Target Metrik Resmi ISIC 2024: Partial AUC @ TPR >= 80% (maks 0,200)",
            font=fonts.heading,
            fill=INK_PRIMARY,
        )

        bar_x = 62
        bar_w = WIDTH - 124
        bar_y = panel_y + 54
        slot_w = bar_w // 4
        for p_idx, (label, score) in enumerate(pauc_steps):
            sx = bar_x + p_idx * slot_w
            sw = slot_w - 14
            highlighted = p_idx <= active_stage
            fill_col = ACCENT_TEAL if p_idx == active_stage else (ACCENT_TEAL_LIGHT if highlighted else BG_SUBTLE)
            txt_col = INK_PRIMARY if highlighted else INK_SECONDARY

            draw.text((sx, bar_y), f"{label} ({score:.3f})", font=fonts.small, fill=txt_col)
            track_y = bar_y + 22
            draw.rounded_rectangle((sx, track_y, sx + sw, track_y + 16), radius=6, fill=BG_SUBTLE)
            ratio = score / 0.200
            if p_idx == active_stage:
                ratio = ratio * (0.35 + 0.65 * min(1.0, local_t * 1.3))
            fill_w = max(12, int(sw * ratio))
            draw.rounded_rectangle((sx, track_y, sx + fill_w, track_y + 16), radius=6, fill=fill_col)

        frames.append(img)

    return frames


def build_tl_cnn_vs_vit_frames(fonts: FontSet) -> list[Image.Image]:
    total_frames = 90  # 6.0 seconds at 15 fps
    frames: list[Image.Image] = []
    lesion_patch = create_synthetic_lesion_patch(size=128)
    lesion_pil = Image.fromarray(lesion_patch)
    cam_cnn_pil = overlay_heatmap(lesion_patch, mode="cnn_local", alpha=0.52)
    att_vit_pil = overlay_heatmap(lesion_patch, mode="vit_global", alpha=0.52)

    for f_idx in range(total_frames):
        phase_two = f_idx >= (total_frames // 2)
        phase_t = ((f_idx % (total_frames // 2)) / float(total_frames // 2))
        pulse_t = (f_idx % 15) / 14.0

        img = Image.new("RGB", (WIDTH, HEIGHT), BG_CANVAS)
        draw = ImageDraw.Draw(img)

        # Header
        draw.text(
            (42, 28),
            "Transfer Learning 2-Tahap & Cara Fokus: Modern CNN vs Vision Transformer",
            font=fonts.title,
            fill=INK_PRIMARY,
        )
        draw.text(
            (42, 66),
            "Mengapa fine-tuning bertahap menjaga bobot pretrained dan bagaimana CNN vs ViT membaca lesi kulit",
            font=fonts.subtitle,
            fill=INK_SECONDARY,
        )

        # Top Lane: 2-Stage Transfer Learning Protocol
        top_y = 108
        top_h = 165
        draw.rounded_rectangle(
            (42, top_y, WIDTH - 42, top_y + top_h),
            radius=12,
            fill=BG_CARD,
            outline=BORDER_MUTED,
            width=2,
        )
        draw.text(
            (62, top_y + 14),
            "Protokol 2-Stage Fine-Tuning (Mencegah Catastrophic Forgetting)",
            font=fonts.heading,
            fill=INK_PRIMARY,
        )

        # Stage 1 box
        s1_x, s1_y, s1_w, s1_h = 62, top_y + 48, 520, 98
        s1_active = not phase_two
        draw.rounded_rectangle(
            (s1_x, s1_y, s1_x + s1_w, s1_y + s1_h),
            radius=10,
            fill=BG_TEAL_TINT if s1_active else BG_SUBTLE,
            outline=BORDER_TEAL if s1_active else BORDER_MUTED,
            width=3 if s1_active else 1,
        )
        draw.text(
            (s1_x + 16, s1_y + 12),
            "TAHAP 1: Linear Probe (Epoch 1-2)",
            font=fonts.heading,
            fill=ACCENT_TEAL if s1_active else INK_PRIMARY,
        )
        draw.text(
            (s1_x + 16, s1_y + 42),
            "Backbone: DIBEKUKAN (fitur tepi/tekstur ImageNet aman)",
            font=fonts.body,
            fill=INK_SECONDARY,
        )
        draw.text(
            (s1_x + 16, s1_y + 66),
            "Head Baru: DILATIH (LR 1e-3) -> stabilkan bobot acak head",
            font=fonts.mono,
            fill=ACCENT_TEAL if s1_active else INK_SECONDARY,
        )

        draw_arrow(
            draw,
            (s1_x + s1_w + 10, s1_y + s1_h // 2),
            (s1_x + s1_w + 92, s1_y + s1_h // 2),
            color=ACCENT_TEAL if phase_two else BORDER_MUTED,
            width=3,
            pulse_t=pulse_t if phase_two else None,
        )

        # Stage 2 box
        s2_x = s1_x + s1_w + 102
        s2_w = 534
        s2_active = phase_two
        draw.rounded_rectangle(
            (s2_x, s1_y, s2_x + s2_w, s1_y + s1_h),
            radius=10,
            fill=BG_TEAL_TINT if s2_active else BG_SUBTLE,
            outline=BORDER_TEAL if s2_active else BORDER_MUTED,
            width=3 if s2_active else 1,
        )
        draw.text(
            (s2_x + 16, s1_y + 12),
            "TAHAP 2: Full Fine-Tuning (Epoch 3-8)",
            font=fonts.heading,
            fill=ACCENT_TEAL if s2_active else INK_PRIMARY,
        )
        draw.text(
            (s2_x + 16, s1_y + 42),
            "Differential LR: Backbone 5e-5 (BN Frozen) | Head 2.5e-4 (5x)",
            font=fonts.body,
            fill=INK_SECONDARY,
        )
        draw.text(
            (s2_x + 16, s1_y + 66),
            "Early Stopping (patience=3) pada val_pAUC -> cegah overfit",
            font=fonts.mono,
            fill=ACCENT_TEAL if s2_active else INK_SECONDARY,
        )

        # Bottom Left Card: Modern CNN (ResNet-50 / ConvNeXt)
        bot_y = 294
        bot_h = 398
        half_w = 584
        draw.rounded_rectangle(
            (42, bot_y, 42 + half_w, bot_y + bot_h),
            radius=12,
            fill=BG_CARD,
            outline=BORDER_MUTED,
            width=2,
        )
        draw.text(
            (62, bot_y + 16),
            "Modern CNN (ResNet-50 / ConvNeXt): Fokus Lokal",
            font=fonts.heading,
            fill=INK_PRIMARY,
        )
        draw.text(
            (62, bot_y + 44),
            "Inductive bias konvolusi memindai tetangga piksel & tepi pigmen",
            font=fonts.body,
            fill=INK_SECONDARY,
        )

        # Lesion image + sliding kernel box
        cnn_img_x, cnn_img_y = 66, bot_y + 84
        img.paste(lesion_pil, (cnn_img_x, cnn_img_y))
        draw.rectangle((cnn_img_x, cnn_img_y, cnn_img_x + 128, cnn_img_y + 128), outline=BORDER_MUTED, width=2)

        # Animated 3x3 / 7x7 sliding kernel scanning around lesion border
        scan_angle = 2.0 * math.pi * phase_t
        kx = int(cnn_img_x + 64 + 34 * math.cos(scan_angle) - 16)
        ky = int(cnn_img_y + 64 + 28 * math.sin(scan_angle) - 16)
        draw.rectangle((kx, ky, kx + 32, ky + 32), outline=ACCENT_TEAL, width=3)
        draw.text((cnn_img_x, cnn_img_y + 136), "Kernel 3x3 / 7x7", font=fonts.mono, fill=ACCENT_TEAL)

        draw_arrow(draw, (cnn_img_x + 134, cnn_img_y + 64), (cnn_img_x + 178, cnn_img_y + 64), ACCENT_TEAL, 3, pulse_t)

        # Pooling box
        pool_x, pool_y = cnn_img_x + 184, cnn_img_y + 18
        draw.rounded_rectangle(
            (pool_x, pool_y, pool_x + 172, pool_y + 92),
            radius=8,
            fill=BG_SUBTLE,
            outline=BORDER_TEAL,
            width=2,
        )
        draw.text((pool_x + 12, pool_y + 14), "Pooling Head", font=fonts.heading, fill=INK_PRIMARY)
        draw.text((pool_x + 12, pool_y + 44), "GAP / catavgmax", font=fonts.mono, fill=ACCENT_TEAL)
        draw.text((pool_x + 12, pool_y + 66), "GAP + GMP (lesi kecil)", font=fonts.small, fill=INK_SECONDARY)

        draw_arrow(draw, (pool_x + 178, cnn_img_y + 64), (pool_x + 220, cnn_img_y + 64), ACCENT_TEAL, 3, pulse_t)

        # Grad-CAM Output
        cam_x = pool_x + 226
        img.paste(cam_cnn_pil, (cam_x, cnn_img_y))
        draw.rectangle((cam_x, cnn_img_y, cam_x + 128, cnn_img_y + 128), outline=BORDER_TEAL, width=2)
        draw.text((cam_x + 10, cnn_img_y + 136), "Grad-CAM Lokal", font=fonts.mono, fill=ACCENT_TEAL)

        # Bottom summary box inside CNN card
        draw.rounded_rectangle(
            (62, bot_y + 276, 42 + half_w - 20, bot_y + bot_h - 18),
            radius=8,
            fill=BG_TEAL_TINT,
            outline=BORDER_TEAL,
            width=1,
        )
        draw_wrapped_text(
            draw,
            "Keunggulan: Hemat parameter & stabil pada data terbatas (MobileNetV4, EfficientNet, ConvNeXt). Catatan: GAP biasa meratakan posisi, sehingga catavgmax membantu menjaga sinyal bintik kecil.",
            (76, bot_y + 290),
            half_w - 68,
            fonts.small,
            INK_PRIMARY,
            line_spacing=5,
        )

        # Bottom Right Card: Vision Transformer (ViT-B/16 / EVA02)
        right_x = 42 + half_w + 28
        draw.rounded_rectangle(
            (right_x, bot_y, right_x + half_w, bot_y + bot_h),
            radius=12,
            fill=BG_CARD,
            outline=BORDER_MUTED,
            width=2,
        )
        draw.text(
            (right_x + 20, bot_y + 16),
            "Vision Transformer (ViT / EVA-02): Konteks Global",
            font=fonts.heading,
            fill=INK_PRIMARY,
        )
        draw.text(
            (right_x + 20, bot_y + 44),
            "Gambar dipecah menjadi patch + [CLS] + Positional Encoding",
            font=fonts.body,
            fill=INK_SECONDARY,
        )

        vit_img_x, vit_img_y = right_x + 24, bot_y + 84
        img.paste(lesion_pil, (vit_img_x, vit_img_y))
        # Draw 4x4 patch grid overlay
        for step in range(0, 129, 32):
            draw.line([(vit_img_x + step, vit_img_y), (vit_img_x + step, vit_img_y + 128)], fill=INK_WHITE, width=1)
            draw.line([(vit_img_x, vit_img_y + step), (vit_img_x + 128, vit_img_y + step)], fill=INK_WHITE, width=1)
        # Highlight two communicating patches (center lesion + outer normal skin)
        draw.rectangle((vit_img_x + 64, vit_img_y + 32, vit_img_x + 96, vit_img_y + 64), outline=ACCENT_AMBER, width=3)
        draw.rectangle((vit_img_x, vit_img_y, vit_img_x + 32, vit_img_y + 32), outline=ACCENT_TEAL, width=3)
        if int(phase_t * 10) % 2 == 0:
            draw.line(
                [(vit_img_x + 80, vit_img_y + 48), (vit_img_x + 16, vit_img_y + 16)],
                fill=ACCENT_AMBER,
                width=2,
            )
        draw.text((vit_img_x, vit_img_y + 136), "14x14 Patch Grid", font=fonts.mono, fill=ACCENT_AMBER)

        draw_arrow(draw, (vit_img_x + 134, vit_img_y + 64), (vit_img_x + 178, vit_img_y + 64), ACCENT_AMBER, 3, pulse_t)

        # Self-attention box
        att_x, att_y = vit_img_x + 184, vit_img_y + 18
        draw.rounded_rectangle(
            (att_x, att_y, att_x + 172, att_y + 92),
            radius=8,
            fill=BG_AMBER_TINT,
            outline=ACCENT_AMBER,
            width=2,
        )
        draw.text((att_x + 12, att_y + 14), "Self-Attention", font=fonts.heading, fill=INK_PRIMARY)
        draw.text((att_x + 12, att_y + 44), "[CLS] <-> Patches", font=fonts.mono, fill=ACCENT_AMBER)
        draw.text((att_x + 12, att_y + 66), "Global context (RoPE)", font=fonts.small, fill=INK_SECONDARY)

        draw_arrow(draw, (att_x + 178, vit_img_y + 64), (att_x + 220, vit_img_y + 64), ACCENT_AMBER, 3, pulse_t)

        # ViT Attention Output
        vit_out_x = att_x + 226
        img.paste(att_vit_pil, (vit_out_x, vit_img_y))
        draw.rectangle((vit_out_x, vit_img_y, vit_out_x + 128, vit_img_y + 128), outline=ACCENT_AMBER, width=2)
        draw.text((vit_out_x + 4, vit_img_y + 136), "[CLS] Attention", font=fonts.mono, fill=ACCENT_AMBER)

        draw.rounded_rectangle(
            (right_x + 20, bot_y + 276, right_x + half_w - 20, bot_y + bot_h - 18),
            radius=8,
            fill=BG_AMBER_TINT,
            outline=ACCENT_AMBER,
            width=1,
        )
        draw_wrapped_text(
            draw,
            "Keunggulan: Membandingkan patch lesi langsung dengan kulit normal di tepi gambar. Butuh pretraining besar (ImageNet-22k / MIM); jika dilatih dari nol pada data kecil, tertinggal dari CNN.",
            (right_x + 34, bot_y + 290),
            half_w - 68,
            fonts.small,
            INK_PRIMARY,
            line_spacing=5,
        )

        frames.append(img)

    return frames


def build_visual_concise_workflow_frames(fonts: FontSet) -> list[Image.Image]:
    """Build a visual-first, minimal-text workflow animation for clean presentation slides."""
    total_frames = 96  # 6.4 seconds at 15 fps
    frames: list[Image.Image] = []

    suspect_large = create_synthetic_lesion_patch(size=168)
    suspect_small = Image.fromarray(suspect_large).resize((86, 86), Image.Resampling.BILINEAR)
    suspect_mini = Image.fromarray(suspect_large).resize((76, 76), Image.Resampling.BILINEAR)
    benign_small = Image.fromarray(create_benign_lesion_patch(size=86))
    cam_overlay = overlay_heatmap(suspect_large, mode="cnn_local", alpha=0.52)

    col_w = 266
    col_h = 468
    gap = 34
    start_x = 56
    top_y = 104

    col_meta = [
        ("1. INPUT LESI", "401k Foto | 1 Pasien"),
        ("2. VISION AI", "5-Fold + 8x TTA"),
        ("3. UGLY DUCKLING", "Foto + Data Pasien"),
        ("4. HASIL & CAM", "Skor + Peta Fokus"),
    ]
    step_labels = ["Input", "Vision AI", "Ugly Duckling", "Hasil & CAM"]

    for f_idx in range(total_frames):
        active_stage = (f_idx * 4) // total_frames
        local_t = ((f_idx * 4) % total_frames) / float(total_frames)
        pulse_t = (f_idx % 16) / 15.0
        global_t = f_idx / float(total_frames)

        img = Image.new("RGB", (WIDTH, HEIGHT), BG_CANVAS)
        draw = ImageDraw.Draw(img)

        # Minimal single-line header + stage pill
        draw.text(
            (56, 34),
            "ISIC 2024 — Alur Deteksi Kanker Kulit",
            font=fonts.title,
            fill=INK_PRIMARY,
        )
        draw.rounded_rectangle(
            (WIDTH - 168, 34, WIDTH - 56, 70),
            radius=8,
            fill=BG_TEAL_TINT,
            outline=BORDER_TEAL,
            width=2,
        )
        draw.text(
            (WIDTH - 144, 43),
            f"0{active_stage + 1} / 04",
            font=fonts.heading,
            fill=ACCENT_TEAL,
        )

        for c_idx, (title_txt, caption_txt) in enumerate(col_meta):
            cx = start_x + c_idx * (col_w + gap)
            is_active = c_idx == active_stage
            is_done = c_idx < active_stage
            border_col = BORDER_TEAL if is_active else (ACCENT_TEAL_LIGHT if is_done else BORDER_MUTED)
            border_w = 3 if is_active else 2

            draw.rounded_rectangle(
                (cx, top_y, cx + col_w, top_y + col_h),
                radius=14,
                fill=BG_CARD,
                outline=border_col,
                width=border_w,
            )

            # Column top badge
            head_bg = ACCENT_TEAL if is_active else BG_SUBTLE
            head_fg = INK_WHITE if is_active else INK_PRIMARY
            draw.rounded_rectangle(
                (cx + 16, top_y + 16, cx + col_w - 16, top_y + 52),
                radius=8,
                fill=head_bg,
            )
            draw.text((cx + 28, top_y + 24), title_txt, font=fonts.heading, fill=head_fg)

            # Column body (purely visual)
            if c_idx == 0:
                # 3 stacked lesion tiles: 2 calm benign + 1 irregular suspect
                bx = cx + 32
                img.paste(benign_small, (bx, top_y + 82))
                draw.rectangle((bx, top_y + 82, bx + 86, top_y + 168), outline=BORDER_MUTED, width=2)

                img.paste(benign_small, (bx + 114, top_y + 82))
                draw.rectangle((bx + 114, top_y + 82, bx + 200, top_y + 168), outline=BORDER_MUTED, width=2)

                # Highlighted suspect tile below
                sx, sy = cx + (col_w - 118) // 2, top_y + 204
                suspect_mid = Image.fromarray(suspect_large).resize((118, 118), Image.Resampling.BILINEAR)
                img.paste(suspect_mid, (sx, sy))
                box_col = ACCENT_CORAL if is_active else BORDER_TEAL
                draw.rectangle((sx, sy, sx + 118, sy + 118), outline=box_col, width=3)

                # Subtle tabular bar icon underneath
                for bar_i, bar_w_ratio in enumerate((0.85, 0.65, 0.75)):
                    by = top_y + 344 + bar_i * 18
                    draw.rounded_rectangle((cx + 42, by, cx + 42 + int(182 * bar_w_ratio), by + 10), radius=4, fill=BG_SUBTLE)
                    draw.rounded_rectangle((cx + 42, by, cx + 42 + int(85 * bar_w_ratio), by + 10), radius=4, fill=ACCENT_TEAL_LIGHT)

            elif c_idx == 1:
                # 3 compact model rows: CNN (sliding kernel), ViT (patch attention), EffNet (feature bars)
                row_y0 = top_y + 78
                row_step = 112

                # Row A: ConvNeXt (CNN sliding kernel)
                img.paste(suspect_mini, (cx + 24, row_y0))
                draw.rectangle((cx + 24, row_y0, cx + 100, row_y0 + 76), outline=BORDER_TEAL, width=2)
                angle = 2.0 * math.pi * global_t
                kx = int(cx + 62 + 16 * math.cos(angle) - 12)
                ky = int(row_y0 + 38 + 14 * math.sin(angle) - 12)
                draw.rectangle((kx, ky, kx + 24, ky + 24), outline=ACCENT_TEAL, width=2)
                draw.text((cx + 116, row_y0 + 14), "ConvNeXt", font=fonts.heading, fill=INK_PRIMARY)
                draw.text((cx + 116, row_y0 + 42), "CNN Lokal", font=fonts.mono, fill=ACCENT_TEAL)

                # Row B: EVA-02 (ViT patch grid + attention line)
                ry_b = row_y0 + row_step
                img.paste(suspect_mini, (cx + 24, ry_b))
                for step in range(0, 77, 19):
                    draw.line([(cx + 24 + step, ry_b), (cx + 24 + step, ry_b + 76)], fill=INK_WHITE, width=1)
                    draw.line([(cx + 24, ry_b + step), (cx + 100, ry_b + step)], fill=INK_WHITE, width=1)
                draw.rectangle((cx + 24, ry_b, cx + 100, ry_b + 76), outline=ACCENT_AMBER, width=2)
                if int(global_t * 16) % 2 == 0:
                    draw.line([(cx + 62, ry_b + 38), (cx + 34, ry_b + 12)], fill=ACCENT_AMBER, width=2)
                draw.text((cx + 116, ry_b + 14), "EVA-02", font=fonts.heading, fill=INK_PRIMARY)
                draw.text((cx + 116, ry_b + 42), "ViT Global", font=fonts.mono, fill=ACCENT_AMBER)

                # Row C: EfficientNetV2 (3 activation bars)
                ry_c = row_y0 + 2 * row_step
                draw.rounded_rectangle((cx + 24, ry_c, cx + 100, ry_c + 76), radius=8, fill=BG_SUBTLE, outline=BORDER_MUTED, width=1)
                for b_i, b_len in enumerate((56, 42, 62)):
                    anim_len = int(b_len * (0.75 + 0.25 * math.sin(global_t * 6.28 + b_i)))
                    by_c = ry_c + 15 + b_i * 19
                    draw.rounded_rectangle((cx + 32, by_c, cx + 32 + anim_len, by_c + 10), radius=4, fill=ACCENT_TEAL)
                draw.text((cx + 116, ry_c + 14), "EffNetV2", font=fonts.heading, fill=INK_PRIMARY)
                draw.text((cx + 116, ry_c + 42), "Efisien", font=fonts.mono, fill=ACCENT_TEAL)

            elif c_idx == 2:
                # Visual Ugly Duckling scatter axis + minimal GBDT tree glyph
                plot_x0, plot_x1 = cx + 26, cx + col_w - 26
                axis_y = top_y + 178
                draw.line([(plot_x0, axis_y), (plot_x1, axis_y)], fill=BORDER_MUTED, width=3)

                # Cluster of 5 normal moles on left
                cluster_pts = [(cx + 50, axis_y - 26), (cx + 68, axis_y + 22), (cx + 82, axis_y - 14), (cx + 96, axis_y + 16), (cx + 112, axis_y - 22)]
                for px, py in cluster_pts:
                    draw.ellipse((px - 9, py - 9, px + 9, py + 9), fill=(180, 184, 188), outline=INK_SECONDARY, width=1)

                # 1 outlier mole popping right
                out_shift = int(8 * math.sin(local_t * math.pi)) if is_active else 0
                ox, oy = cx + 214 + out_shift, axis_y - 30
                draw.line([(cx + 124, axis_y), (ox, oy)], fill=ACCENT_CORAL, width=2)
                draw.ellipse((ox - 15, oy - 15, ox + 15, oy + 15), fill=ACCENT_CORAL, outline=INK_PRIMARY, width=2)
                draw.text((cx + 156, axis_y - 84), "Z-Score!", font=fonts.heading, fill=ACCENT_CORAL)

                # Minimal 3-node decision tree glyph (GBDT)
                tx = cx + col_w // 2
                ty = top_y + 258
                draw.line([(tx, ty + 16), (tx - 54, ty + 66)], fill=BORDER_TEAL, width=2)
                draw.line([(tx, ty + 16), (tx + 54, ty + 66)], fill=BORDER_TEAL, width=2)
                draw.line([(tx + 54, ty + 66), (tx + 24, ty + 112)], fill=BORDER_TEAL, width=2)
                draw.line([(tx + 54, ty + 66), (tx + 84, ty + 112)], fill=ACCENT_CORAL, width=2)
                draw.rounded_rectangle((tx - 32, ty, tx + 32, ty + 28), radius=6, fill=BG_TEAL_TINT, outline=BORDER_TEAL, width=2)
                draw.text((tx - 21, ty + 6), "GBDT", font=fonts.mono, fill=ACCENT_TEAL)
                draw.ellipse((tx - 64, ty + 56, tx - 44, ty + 76), fill=BG_SUBTLE, outline=BORDER_MUTED, width=2)
                draw.ellipse((tx + 44, ty + 56, tx + 64, ty + 76), fill=BG_TEAL_TINT, outline=BORDER_TEAL, width=2)
                draw.ellipse((tx + 14, ty + 102, tx + 34, ty + 122), fill=BG_SUBTLE, outline=BORDER_MUTED, width=2)
                draw.ellipse((tx + 74, ty + 102, tx + 94, ty + 122), fill=ACCENT_CORAL, outline=INK_PRIMARY, width=2)

            else:
                # Col 4: Large Grad-CAM overlay + Risk Gauge + pAUC badge
                cam_x = cx + (col_w - 168) // 2
                cam_y = top_y + 76
                img.paste(cam_overlay, (cam_x, cam_y))
                draw.rectangle((cam_x, cam_y, cam_x + 168, cam_y + 168), outline=BORDER_TEAL, width=3)

                # Gauge bar
                gx0, gx1 = cx + 28, cx + col_w - 28
                gy = top_y + 274
                draw.text((gx0, gy - 22), "RISIKO TERKALIBRASI", font=fonts.small, fill=INK_SECONDARY)
                draw.rounded_rectangle((gx0, gy, gx1, gy + 20), radius=8, fill=BG_SUBTLE)
                fill_ratio = 0.84 * (0.35 + 0.65 * local_t) if is_active else 0.84
                draw.rounded_rectangle(
                    (gx0, gy, gx0 + max(18, int((gx1 - gx0) * fill_ratio)), gy + 20),
                    radius=8,
                    fill=ACCENT_CORAL,
                )

                # Minimal result pills
                draw.rounded_rectangle((gx0, top_y + 322, gx1, top_y + 372), radius=10, fill=BG_TEAL_TINT, outline=BORDER_TEAL, width=2)
                draw.text((gx0 + 24, top_y + 337), "pAUC  ~0,185", font=fonts.heading, fill=ACCENT_TEAL)

            # Bottom short caption inside column
            draw.rounded_rectangle(
                (cx + 16, top_y + col_h - 50, cx + col_w - 16, top_y + col_h - 14),
                radius=8,
                fill=BG_TEAL_TINT if is_active else BG_SUBTLE,
            )
            draw.text(
                (cx + 28, top_y + col_h - 40),
                caption_txt,
                font=fonts.mono,
                fill=ACCENT_TEAL if is_active else INK_SECONDARY,
            )

            if c_idx < 3:
                ax0 = cx + col_w + 4
                ax1 = cx + col_w + gap - 4
                ay = top_y + col_h // 2
                arrow_col = ACCENT_TEAL if c_idx <= active_stage else BORDER_MUTED
                draw_arrow(draw, (ax0, ay), (ax1, ay), arrow_col, width=3, pulse_t=pulse_t if c_idx == active_stage else None)

        # Bottom Minimal Stepper Bar
        line_y = 638
        node_xs = [start_x + i * (col_w + gap) + col_w // 2 for i in range(4)]
        draw.line([(node_xs[0], line_y), (node_xs[-1], line_y)], fill=BORDER_MUTED, width=4)
        draw.line([(node_xs[0], line_y), (node_xs[active_stage], line_y)], fill=ACCENT_TEAL, width=4)
        for idx, nx in enumerate(node_xs):
            done_or_act = idx <= active_stage
            r = 12 if idx == active_stage else 9
            dot_fill = ACCENT_TEAL if done_or_act else BG_CARD
            dot_out = BORDER_TEAL if done_or_act else BORDER_MUTED
            draw.ellipse((nx - r, line_y - r, nx + r, line_y + r), fill=dot_fill, outline=dot_out, width=3)
            draw.text(
                (nx - 42, line_y + 20),
                step_labels[idx],
                font=fonts.heading if idx == active_stage else fonts.body,
                fill=ACCENT_TEAL if idx == active_stage else INK_SECONDARY,
            )

        frames.append(img)

    return frames


def main() -> None:
    fonts = load_fonts()

    concise_frames = build_visual_concise_workflow_frames(fonts)
    concise_gif = FIGURES_DIR / "workflow_isic2024_visual_concise.gif"
    concise_webp = FIGURES_DIR / "workflow_isic2024_visual_concise.webp"
    encode_frames_to_gif_and_webp(concise_frames, concise_gif, concise_webp)
    logger.info(
        "Generated %s (%.1f KB) & %s (%.1f KB)",
        concise_gif.name,
        concise_gif.stat().st_size / 1024,
        concise_webp.name,
        concise_webp.stat().st_size / 1024,
    )

    end2end_frames = build_end2end_workflow_frames(fonts)
    end2end_gif = FIGURES_DIR / "workflow_isic2024_end2end.gif"
    end2end_webp = FIGURES_DIR / "workflow_isic2024_end2end.webp"
    encode_frames_to_gif_and_webp(end2end_frames, end2end_gif, end2end_webp)
    logger.info(
        "Generated %s (%.1f KB) & %s (%.1f KB)",
        end2end_gif.name,
        end2end_gif.stat().st_size / 1024,
        end2end_webp.name,
        end2end_webp.stat().st_size / 1024,
    )

    tl_frames = build_tl_cnn_vs_vit_frames(fonts)
    tl_gif = FIGURES_DIR / "workflow_tl_cnn_vs_vit.gif"
    tl_webp = FIGURES_DIR / "workflow_tl_cnn_vs_vit.webp"
    encode_frames_to_gif_and_webp(tl_frames, tl_gif, tl_webp)
    logger.info(
        "Generated %s (%.1f KB) & %s (%.1f KB)",
        tl_gif.name,
        tl_gif.stat().st_size / 1024,
        tl_webp.name,
        tl_webp.stat().st_size / 1024,
    )

    WEB_WORKFLOWS_DIR.mkdir(parents=True, exist_ok=True)
    for asset_path in (concise_gif, concise_webp, end2end_gif, end2end_webp, tl_gif, tl_webp):
        shutil.copy2(asset_path, WEB_WORKFLOWS_DIR / asset_path.name)
    logger.info("Copied workflow animations to %s", WEB_WORKFLOWS_DIR)


if __name__ == "__main__":
    main()
