"""Programmatic bt709 16-235 TV-legal Opening Title & Closing Dedication card renderer."""

from __future__ import annotations

import math
import random
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .package_loader import FilmPackage, NormalizedClip, OrderSpec


SERIF_BOLD_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
]
SERIF_REG_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
]
SERIF_ITALIC_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
]


def _ffmpeg() -> str:
    return shutil.which("ffmpeg") or "ffmpeg"


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _detect_card_style(pkg: FilmPackage) -> str:
    spec = pkg.card_spec
    if spec.get("style"):
        return str(spec["style"])
    if "winter" in pkg.film_id or "holiday" in pkg.film_id:
        return "winter_star"
    return "forest_gold"


def _make_forest_gold_bg(bg_path: Path, width: int, height: int) -> Image.Image:
    base = Image.open(bg_path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    base = base.filter(ImageFilter.GaussianBlur(radius=max(14, int(round(20 * width / 1920.0)))))

    # Warm sepia-forest tint (keeps bright highlights comfortably <= 220 Y)
    forest = Image.new("RGB", (width, height), (28, 38, 25))
    bg = Image.blend(base, forest, alpha=0.54)

    # Soft radial edge vignette
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    cx, cy = width // 2, height // 2
    max_r = int(math.hypot(cx, cy))
    for r in range(max_r, int(max_r * 0.35), -24):
        t = (r - max_r * 0.35) / (max_r * 0.65)
        alpha = int(115 * min(1.0, max(0.0, t)))
        odraw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(16, 20, 14, alpha), width=26)

    bg = Image.alpha_composite(bg.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(bg)
    m_out = int(round(68 * width / 1920.0))
    m_in = int(round(84 * width / 1920.0))
    draw.rectangle([m_out, m_out, width - m_out, height - m_out], outline=(218, 198, 146), width=2)
    draw.rectangle([m_in, m_in, width - m_in, height - m_in], outline=(164, 150, 110), width=1)
    return bg


def _make_winter_star_bg(bg_path: Path, width: int, height: int, seed: int) -> Image.Image:
    base = Image.open(bg_path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    base = base.filter(ImageFilter.GaussianBlur(radius=18))

    # Deep midnight navy-pine ground (target Y ~24-32, TV-legal, zero crush)
    navy_pine = Image.new("RGB", (width, height), (18, 28, 44))
    bg = Image.blend(navy_pine, base, alpha=0.22)

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    cx, cy = width // 2, height // 2
    for r in range(520, 0, -20):
        alpha = int(18 * (1 - r / 520))
        odraw.ellipse([cx - r, cy - int(r * 0.65), cx + r, cy + int(r * 0.65)], fill=(255, 224, 150, alpha))

    rng = random.Random(seed)
    for _ in range(75):
        x = rng.randint(40, width - 40)
        y = rng.randint(40, height - 40)
        if 240 < x < width - 240 and 190 < y < height - 190:
            continue
        rad = rng.randint(1, 4)
        a = rng.randint(45, 130)
        col = (248, 236, 198, a) if rng.random() < 0.35 else (225, 238, 255, a)
        odraw.ellipse([x - rad, y - rad, x + rad, y + rad], fill=col)

    bg = Image.alpha_composite(bg.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(bg)
    draw.rectangle([44, 44, width - 44, height - 44], outline=(218, 188, 122), width=2)
    draw.rectangle([56, 56, width - 56, height - 56], outline=(156, 136, 94), width=1)
    return bg


def _draw_flourish(draw: ImageDraw.ImageDraw, cx: int, y: int, half_w: int, star: bool) -> None:
    gold = (228, 196, 124)
    gap = 22 if star else 16
    draw.line([(cx - half_w, y), (cx - gap, y)], fill=gold, width=2)
    draw.line([(cx + gap, y), (cx + half_w, y)], fill=gold, width=2)
    if star:
        pts = []
        for i in range(10):
            ang = math.radians(-90 + i * 36)
            r = 12 if i % 2 == 0 else 5
            pts.append((cx + r * math.cos(ang), y + r * math.sin(ang)))
        draw.polygon(pts, fill=(232, 208, 138))
    else:
        d = 6
        draw.polygon([(cx, y - d), (cx + d, y), (cx, y + d), (cx - d, y)], fill=(232, 208, 138))


def _wrap_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_w: int,
) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bb = draw.textbbox((0, 0), cand, font=font)
        if (bb[2] - bb[0]) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _draw_centered_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_candidates: list[str],
    base_size: int,
    y_center: int,
    fill: tuple[int, int, int],
    width: int,
    max_lines: int = 3,
) -> None:
    max_w = int(width * 0.78)
    size = max(14, base_size)
    font = _load_font(font_candidates, size)
    lines = _wrap_lines(draw, text, font, max_w)
    while size > 14 and len(lines) > max_lines:
        size -= 4
        font = _load_font(font_candidates, size)
        lines = _wrap_lines(draw, text, font, max_w)

    line_h = int(round(size * 1.32))
    total_h = line_h * len(lines)
    y = y_center - total_h // 2
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        tw = bb[2] - bb[0]
        x = (width - tw) // 2
        draw.text((x, y + 3), ln, font=font, fill=(10, 14, 18))
        draw.text((x, y), ln, font=font, fill=fill)
        y += line_h


def _format_card_lines(spec_section: dict[str, Any], order: OrderSpec) -> dict[str, str]:
    body = order.dedication_body.strip()
    sig = order.dedication_signature.strip()
    l1_raw = str(spec_section.get("line1", ""))
    if "for {name}" in l1_raw.lower() and order.child_name:
        pat = re.compile(rf"^\s*for\s+{re.escape(order.child_name)}\s*[,:\-–—]?\s*", re.IGNORECASE)
        body = pat.sub("", body).strip()

    out = {}
    for k in ("line1", "line2", "line3"):
        if k not in spec_section:
            continue
        val = str(spec_section[k])
        val = (
            val.replace("{name}", order.child_name)
            .replace("{dedication_body}", body)
            .replace("{dedication_signature}", sig)
        )
        out[k] = val.strip()
    return out


def encode_bt709_card(
    png_path: Path,
    mp4_path: Path,
    duration: float,
    fade_in_sec: float = 0.60,
    fade_out_sec: float = 0.60,
    fps: int = 24,
) -> None:
    """Encode PNG card to 1280x720 24fps Rec.709 (1-1-1) 16-235 TV-legal MP4."""
    fade_out_start = max(0.0, duration - fade_out_sec)
    vf_parts = [
        "scale=1280:720:flags=lanczos:in_range=full:out_range=tv:in_color_matrix=bt709:out_color_matrix=bt709",
        f"fps={fps}",
    ]
    if fade_in_sec > 0:
        vf_parts.append(f"fade=t=in:st=0:d={fade_in_sec:.2f}")
    if fade_out_sec > 0:
        vf_parts.append(f"fade=t=out:st={fade_out_start:.2f}:d={fade_out_sec:.2f}")
    vf_parts.extend([
        "format=yuv420p",
        "limiter=min=16:max=235:planes=1",
        "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
    ])
    cmd = [
        _ffmpeg(),
        "-y",
        "-v",
        "error",
        "-loop",
        "1",
        "-framerate",
        str(fps),
        "-t",
        f"{duration:.3f}",
        "-i",
        str(png_path),
        "-vf",
        ",".join(vf_parts),
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-r",
        str(fps),
        "-video_track_timescale",
        "12288",
        "-movflags",
        "+faststart",
        "-an",
        str(mp4_path),
    ]
    subprocess.run(cmd, check=True)


def render_story_cards(
    pkg: FilmPackage,
    order: OrderSpec,
    order_dir: Path,
    card_durations: dict[str, float] | None = None,
) -> dict[str, Path]:
    """Render Opening Title & Closing Dedication PNGs + bt709 16-235 MP4s."""
    cards_dir = order_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    style = _detect_card_style(pkg)
    spec = pkg.card_spec
    w = int(spec.get("width", 1280))
    h = int(spec.get("height", 720))

    # TV-legal text colors (all RGB channels <= 232)
    cream = (232, 224, 206)
    gold = (228, 198, 128)
    soft_cream = (224, 216, 198)

    rendered: dict[str, Path] = {}
    card_clips: list[NormalizedClip] = [c for c in pkg.clips if c.slot_type == "card"]

    for clip in card_clips:
        kind = clip.card_kind or ("title" if clip.seq == 0 else "dedication")
        section = spec.get(kind, {})
        bg_rel = section.get("bg_file", f"cards/{kind}_bg.png")
        bg_path = pkg.pkg_dir / bg_rel
        if not bg_path.is_file():
            raise FileNotFoundError(f"Missing card background for {clip.clip_id}: {bg_path}")

        if style == "winter_star":
            img = _make_winter_star_bg(bg_path, w, h, seed=2026 if kind == "title" else 2027)
        else:
            img = _make_forest_gold_bg(bg_path, w, h)

        draw = ImageDraw.Draw(img)
        lines = _format_card_lines(section, order)
        is_star = style == "winter_star"
        scale_y = h / 720.0

        if kind == "title":
            _draw_centered_wrapped(
                draw,
                lines.get("line1", "").upper(),
                SERIF_REG_CANDIDATES,
                int(round(22 * scale_y)),
                int(round(200 * scale_y)),
                gold,
                w,
                max_lines=1,
            )
            _draw_centered_wrapped(
                draw,
                lines.get("line2", pkg.title),
                SERIF_BOLD_CANDIDATES,
                int(round(64 * scale_y)),
                int(round(290 * scale_y)),
                cream,
                w,
                max_lines=2,
            )
            _draw_flourish(draw, w // 2, int(round(368 * scale_y)), int(round(165 * w / 1280.0)), star=is_star)
            _draw_centered_wrapped(
                draw,
                lines.get("line3", f"Starring {order.child_name}"),
                SERIF_ITALIC_CANDIDATES,
                int(round(42 * scale_y)),
                int(round(432 * scale_y)),
                soft_cream if not is_star else gold,
                w,
                max_lines=1,
            )
        else:
            if "line3" in lines:
                # 3-line dedication: salutation / body / signature
                _draw_flourish(draw, w // 2, int(round(190 * scale_y)), int(round(145 * w / 1280.0)), star=is_star)
                _draw_centered_wrapped(
                    draw,
                    lines["line1"],
                    SERIF_ITALIC_CANDIDATES,
                    int(round(44 * scale_y)),
                    int(round(260 * scale_y)),
                    gold,
                    w,
                    max_lines=1,
                )
                _draw_centered_wrapped(
                    draw,
                    lines["line2"],
                    SERIF_REG_CANDIDATES,
                    int(round(38 * scale_y)),
                    int(round(365 * scale_y)),
                    cream,
                    w,
                    max_lines=3,
                )
                _draw_centered_wrapped(
                    draw,
                    lines["line3"],
                    SERIF_ITALIC_CANDIDATES,
                    int(round(36 * scale_y)),
                    int(round(470 * scale_y)),
                    soft_cream,
                    w,
                    max_lines=2,
                )
                _draw_flourish(draw, w // 2, int(round(545 * scale_y)), int(round(145 * w / 1280.0)), star=is_star)
            else:
                # 2-line dedication: body / signature
                _draw_flourish(draw, w // 2, int(round(225 * scale_y)), int(round(150 * w / 1280.0)), star=is_star)
                _draw_centered_wrapped(
                    draw,
                    lines.get("line1", order.dedication_body),
                    SERIF_BOLD_CANDIDATES,
                    int(round(42 * scale_y)),
                    int(round(315 * scale_y)),
                    cream,
                    w,
                    max_lines=3,
                )
                _draw_centered_wrapped(
                    draw,
                    lines.get("line2", order.dedication_signature),
                    SERIF_ITALIC_CANDIDATES,
                    int(round(34 * scale_y)),
                    int(round(415 * scale_y)),
                    gold,
                    w,
                    max_lines=2,
                )
                _draw_flourish(draw, w // 2, int(round(485 * scale_y)), int(round(120 * w / 1280.0)), star=is_star)

        png_out = cards_dir / f"card_{clip.clip_id}_{kind}_{order.slug}.png"
        mp4_out = cards_dir / f"card_{clip.clip_id}_{kind}_{order.slug}.mp4"
        img.save(png_out, format="PNG", optimize=True)

        default_dur = max(0.5, clip.out_sec - clip.in_sec)
        dur = (card_durations or {}).get(clip.clip_id, default_dur)
        encode_bt709_card(
            png_out,
            mp4_out,
            duration=dur,
            fade_in_sec=clip.fade_in_sec,
            fade_out_sec=clip.fade_out_sec,
            fps=pkg.fps,
        )
        rendered[clip.clip_id] = mp4_out

    return rendered
