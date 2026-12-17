"""Automated Full-Res Frame Extraction, Likeness, Edge-Leak & Broadcast QA Gate."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .package_loader import FilmPackage, OrderSpec
from .video_runner import ffprobe_video


SAMPLE_TIMESTAMPS = [0.5, 2.0, 3.5]


def _ffmpeg() -> str:
    return shutil.which("ffmpeg") or "ffmpeg"


def _ffprobe() -> str:
    return shutil.which("ffprobe") or "ffprobe"


def _extract_frame(mp4_path: Path, ts: float, out_png: Path) -> None:
    subprocess.run(
        [
            _ffmpeg(),
            "-y",
            "-v",
            "error",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(mp4_path),
            "-frames:v",
            "1",
            str(out_png),
        ],
        check=True,
    )


def _laplacian_sharpness(rgb: np.ndarray) -> float:
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def _rgb_hist_cosine(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float:
    ha, _ = np.histogramdd(a_rgb.reshape(-1, 3), bins=(8, 8, 8), range=[(0, 256), (0, 256), (0, 256)])
    hb, _ = np.histogramdd(b_rgb.reshape(-1, 3), bins=(8, 8, 8), range=[(0, 256), (0, 256), (0, 256)])
    va = ha.ravel().astype(np.float64)
    vb = hb.ravel().astype(np.float64)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _signalstats_frame(png_path: Path) -> dict[str, float]:
    proc = subprocess.run(
        [
            _ffmpeg(),
            "-hide_banner",
            "-i",
            str(png_path),
            "-vf",
            "signalstats,metadata=mode=print:file=-",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    text = proc.stdout + "\n" + proc.stderr
    out: dict[str, float] = {}
    for key in ("YMIN", "YAVG", "YMAX", "SATAVG"):
        m = re.search(rf"lavfi\.signalstats\.{key}=([\d.]+)", text)
        if m:
            out[key] = float(m.group(1))
    return out


def _probe_stream_details(mp4_path: Path) -> dict[str, Any]:
    raw = subprocess.check_output(
        [
            _ffprobe(),
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,profile,width,height,r_frame_rate,nb_frames,"
            "color_space,color_primaries,color_transfer,color_range,sample_rate,channels:format=duration",
            "-of",
            "json",
            str(mp4_path),
        ],
        text=True,
    )
    data = json.loads(raw)
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
    return {"video": v, "audio": a, "duration": float(data.get("format", {}).get("duration", 0.0))}


def _measure_mp4_loudness(mp4_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            _ffmpeg(),
            "-hide_banner",
            "-i",
            str(mp4_path),
            "-af",
            "loudnorm=I=-14.0:TP=-1.5:LRA=9.0:print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr, re.S)
    return json.loads(m.group(0)) if m else {}


def _measure_mp4_luma_bounds(mp4_path: Path, sample_every_sec: float = 8.0) -> dict[str, float]:
    """Sample frames evenly across the final delivery MP4 to verify 16-235 broadcast legality."""
    proc = subprocess.run(
        [
            _ffmpeg(),
            "-hide_banner",
            "-i",
            str(mp4_path),
            "-vf",
            f"fps=1/{sample_every_sec:.1f},signalstats,metadata=mode=print:file=-",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    txt = proc.stdout + "\n" + proc.stderr
    ymins = [float(x) for x in re.findall(r"lavfi\.signalstats\.YMIN=([\d.]+)", txt)]
    ylows = [float(x) for x in re.findall(r"lavfi\.signalstats\.YLOW=([\d.]+)", txt)]
    yhighs = [float(x) for x in re.findall(r"lavfi\.signalstats\.YHIGH=([\d.]+)", txt)]
    ymaxs = [float(x) for x in re.findall(r"lavfi\.signalstats\.YMAX=([\d.]+)", txt)]
    yavgs = [float(x) for x in re.findall(r"lavfi\.signalstats\.YAVG=([\d.]+)", txt)]
    sats = [float(x) for x in re.findall(r"lavfi\.signalstats\.SATAVG=([\d.]+)", txt)]
    return {
        "sampled_frames": len(ymins),
        "min_ymin": min(ymins) if ymins else -1.0,
        "min_ylow": min(ylows) if ylows else -1.0,
        "max_yhigh": max(yhighs) if yhighs else -1.0,
        "max_ymax": max(ymaxs) if ymaxs else -1.0,
        "avg_yavg": round(sum(yavgs) / len(yavgs), 2) if yavgs else -1.0,
        "avg_sat": round(sum(sats) / len(sats), 2) if sats else -1.0,
    }


def _try_insightface_similarity(ref_crop_path: Path, frame_png: Path) -> float | None:
    try:
        from insightface.app import FaceAnalysis  # type: ignore
        import cv2  # type: ignore
    except Exception:
        return None
    try:
        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(320, 320))
        ref_im = cv2.imread(str(ref_crop_path))
        frm_im = cv2.imread(str(frame_png))
        rf = app.get(ref_im)
        ff = app.get(frm_im)
        if not rf or not ff:
            return 0.0
        e1 = rf[0].normed_embedding
        e2 = ff[0].normed_embedding
        return float(np.dot(e1, e2))
    except Exception:
        return None


def _build_frame_grid(rows: list[tuple[str, list[Path]]], out_png: Path) -> None:
    if not rows:
        return
    tw, th = 320, 180
    pad = 8
    cols = 3
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, len(rows) * (th + 22) + pad), (20, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for r_idx, (cid, fpaths) in enumerate(rows):
        y0 = pad + r_idx * (th + 22)
        draw.text((pad, y0), f"{cid} - 0.5s / 2.0s / 3.5s", fill=(230, 224, 200))
        for c_idx, fp in enumerate(fpaths[:cols]):
            x0 = pad + c_idx * (tw + pad)
            with Image.open(fp) as im:
                thumb = im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (x0, y0 + 18))
    canvas.save(out_png, format="PNG", optimize=True)


def run_qa_gate(
    pkg: FilmPackage,
    order: OrderSpec,
    child_crop_path: Path,
    personalized_videos: dict[str, Path],
    stitch_info: dict[str, Any] | None,
    order_dir: Path,
    mock_mode: bool = False,
) -> dict[str, Any]:
    """
    Extract full-resolution 1280x720 frames (0.5s, 2.0s, 3.5s) on all personalized clips,
    compute quantitative likeness/edge/stability checks, audit broadcast Rec.709 & LUFS specs,
    and write defects-first qa_report.json + qa_report.md.
    """
    qa_dir = order_dir / "qa_frames"
    qa_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(child_crop_path) as cim:
        crop_rgb = np.asarray(cim.convert("RGB"), dtype=np.uint8)
    # Center facial zone of 600x600 source crop for skin/color distribution anchor
    crop_face_patch = crop_rgb[120:420, 150:450]

    defects: list[str] = []
    warnings: list[str] = []
    clip_reports: list[dict[str, Any]] = []
    grid_rows: list[tuple[str, list[Path]]] = []

    pers_clips = [c for c in pkg.clips if c.slot_type == "personalized"]
    for clip in pers_clips:
        cid = clip.clip_id
        vpath = personalized_videos.get(cid)
        if not vpath or not vpath.is_file():
            defects.append(f"[{cid}] Missing personalized video file")
            clip_reports.append({"clip_id": cid, "status": "FAIL", "issues": ["missing_video"]})
            continue

        probe = ffprobe_video(vpath)
        clip_issues: list[str] = []
        clip_warns: list[str] = []
        if probe["width"] != 1280 or probe["height"] != 720:
            clip_issues.append(f"bad_dims={probe['width']}x{probe['height']}")
        if probe["audio"] != "NONE":
            if mock_mode:
                clip_warns.append("mock_audio_present(stripped_by_stitcher)")
            else:
                clip_issues.append(f"unexpected_audio={probe['audio']}")
        if probe["duration"] < 3.8:
            clip_issues.append(f"short_duration={probe['duration']}s")

        assert clip.template_file is not None
        with Image.open(clip.template_file) as tim:
            tpl_rgb = np.asarray(tim.convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS), dtype=np.uint8)

        frame_paths: list[Path] = []
        frame_metrics: list[dict[str, Any]] = []
        frame_rgbs: list[np.ndarray] = []

        for ts in SAMPLE_TIMESTAMPS:
            safe_ts = min(ts, max(0.1, probe["duration"] - 0.1))
            fpng = qa_dir / f"{cid}_{ts:.1f}s.png"
            _extract_frame(vpath, safe_ts, fpng)
            frame_paths.append(fpng)

            with Image.open(fpng) as fim:
                frgb = np.asarray(fim.convert("RGB"), dtype=np.uint8)
            frame_rgbs.append(frgb)

            sig = _signalstats_frame(fpng)
            # Center bust head region (top-mid 15%-60% height, center 30%-70% width)
            center_patch = frgb[108:432, 384:896]
            color_sim = _rgb_hist_cosine(crop_face_patch, center_patch)
            sharp = _laplacian_sharpness(center_patch)

            # Edge-leak check comparing outermost 3% strip against adjacent inner 3% strip
            strip_w = int(1280 * 0.03)
            r_outer = frgb[:, -strip_w:].astype(np.float32)
            r_inner = frgb[:, -2 * strip_w:-strip_w].astype(np.float32)
            l_outer = frgb[:, :strip_w].astype(np.float32)
            l_inner = frgb[:, strip_w:2 * strip_w].astype(np.float32)
            right_jump = float(np.mean(np.abs(r_outer.mean(axis=(0, 1)) - r_inner.mean(axis=(0, 1)))))
            left_jump = float(np.mean(np.abs(l_outer.mean(axis=(0, 1)) - l_inner.mean(axis=(0, 1)))))

            # Brightness-normalized outer-strip delta vs mannequin template
            r_tpl = tpl_rgb[:, -strip_w:].astype(np.float32)
            l_tpl = tpl_rgb[:, :strip_w].astype(np.float32)
            r_diff_norm = float(np.mean(np.abs((r_outer - r_outer.mean()) - (r_tpl - r_tpl.mean()))))
            l_diff_norm = float(np.mean(np.abs((l_outer - l_outer.mean()) - (l_tpl - l_tpl.mean()))))

            arcface = _try_insightface_similarity(child_crop_path, fpng)
            if arcface is not None and arcface < 0.32:
                clip_warns.append(f"low_arcface_sim@{ts:.1f}s={arcface:.3f}")
            if sharp < 35.0:
                clip_warns.append(f"soft_focus@{ts:.1f}s(lap={sharp:.1f})")
            if right_jump >= 13.0 and r_diff_norm >= 18.0 and not clip.vf_override:
                clip_warns.append(f"right_edge_leak@{ts:.1f}s(jump={right_jump:.1f})")
            if left_jump >= 16.0 and l_diff_norm >= 18.0 and not clip.vf_override:
                clip_warns.append(f"left_edge_leak@{ts:.1f}s(jump={left_jump:.1f})")

            frame_metrics.append({
                "ts": ts,
                "frame_png": str(fpng),
                "signalstats": sig,
                "center_hist_sim": round(color_sim, 3),
                "sharpness_lap_var": round(sharp, 1),
                "left_edge_jump": round(left_jump, 1),
                "left_tpl_norm_mae": round(l_diff_norm, 1),
                "right_edge_jump": round(right_jump, 1),
                "right_tpl_norm_mae": round(r_diff_norm, 1),
                "arcface_cosine": round(arcface, 3) if arcface is not None else None,
            })

        # Temporal background stability (0.5s vs 3.5s outer 12% edges)
        bg_stability_mae = 0.0
        if len(frame_rgbs) >= 3:
            w_m = int(1280 * 0.12)
            diff_l = np.abs(frame_rgbs[0][:, :w_m].astype(np.float32) - frame_rgbs[-1][:, :w_m].astype(np.float32))
            diff_r = np.abs(frame_rgbs[0][:, -w_m:].astype(np.float32) - frame_rgbs[-1][:, -w_m:].astype(np.float32))
            bg_stability_mae = float((np.mean(diff_l) + np.mean(diff_r)) / 2.0)

        grid_rows.append((cid, frame_paths))
        for msg in clip_issues:
            defects.append(f"[{cid}] {msg}")
        for msg in clip_warns:
            warnings.append(f"[{cid}] {msg}")

        status = "FAIL" if clip_issues else ("WARN" if clip_warns else "PASS")
        clip_reports.append({
            "clip_id": cid,
            "status": status,
            "video_path": str(vpath),
            "probe": probe,
            "bg_stability_mae": round(bg_stability_mae, 2),
            "vf_override_applied": clip.vf_override or None,
            "issues": clip_issues,
            "warnings": clip_warns,
            "frames": frame_metrics,
        })

    grid_png = qa_dir / "qa_personalized_grid.png"
    _build_frame_grid(grid_rows, grid_png)

    # Final delivery MP4 broadcast audit
    master_qa: dict[str, Any] = {"checked": False}
    if stitch_info and stitch_info.get("delivery_mp4"):
        dmp4 = Path(stitch_info["delivery_mp4"])
        if dmp4.is_file():
            st = _probe_stream_details(dmp4)
            v = st["video"]
            a = st["audio"]
            dur = st["duration"]
            luma = _measure_mp4_luma_bounds(dmp4)
            loud = _measure_mp4_loudness(dmp4)
            input_i = float(loud.get("input_i", -99.0)) if loud else -99.0
            input_tp = float(loud.get("input_tp", 0.0)) if loud else 0.0

            if int(v.get("width", 0)) != 1280 or int(v.get("height", 0)) != 720:
                defects.append(f"[MASTER] Resolution {v.get('width')}x{v.get('height')} != 1280x720")
            if v.get("r_frame_rate") != f"{pkg.fps}/1":
                defects.append(f"[MASTER] Frame rate {v.get('r_frame_rate')} != {pkg.fps}/1")
            for tag in ("color_space", "color_primaries", "color_transfer"):
                if v.get(tag) != "bt709":
                    defects.append(f"[MASTER] {tag}={v.get(tag)} != bt709")
            if v.get("color_range") != "tv":
                defects.append(f"[MASTER] color_range={v.get('color_range')} != tv")
            if dur < pkg.min_runtime_sec:
                defects.append(f"[MASTER] Runtime {dur:.2f}s < floor {pkg.min_runtime_sec:.2f}s")
            if luma["min_ylow"] >= 0 and luma["min_ylow"] < 16:
                warnings.append(f"[MASTER] Sampled YLOW={luma['min_ylow']:.1f} (<16)")
            if luma["max_yhigh"] > 235:
                warnings.append(f"[MASTER] Sampled YHIGH={luma['max_yhigh']:.1f} (>235)")
            if luma["min_ymin"] >= 0 and luma["min_ymin"] < 5:
                warnings.append(f"[MASTER] Extreme DCT YMIN={luma['min_ymin']:.1f} (<5)")
            if luma["max_ymax"] > 250:
                warnings.append(f"[MASTER] Extreme DCT YMAX={luma['max_ymax']:.1f} (>250)")
            if int(a.get("sample_rate", 0)) != 48000 or int(a.get("channels", 0)) != 2:
                defects.append(f"[MASTER] Audio {a.get('sample_rate')}Hz ch={a.get('channels')} != 48kHz stereo")
            if not (-14.8 <= input_i <= -13.2):
                defects.append(f"[MASTER] Loudness I={input_i:.2f} LUFS out of [-14.8, -13.2]")
            if input_tp > -1.0:
                defects.append(f"[MASTER] True peak TP={input_tp:.2f} dBTP exceeds -1.0 dBTP ceiling")
            elif input_tp > -1.45:
                warnings.append(
                    f"[MASTER] Post-AAC True Peak {input_tp:.2f} dBTP slightly above -1.5 dBTP target "
                    "(still <= -1.0 dBTP broadcast ceiling)"
                )

            aud_info = stitch_info.get("audio_info", {})
            voice_end = float(aud_info.get("voice_end_sec", 0.0))
            if voice_end > dur - 0.3:
                defects.append(f"[MASTER] Narration voice_end={voice_end:.2f}s too close to video end {dur:.2f}s")

            master_qa = {
                "checked": True,
                "file": str(dmp4),
                "duration_sec": round(dur, 3),
                "nb_frames": int(v.get("nb_frames", 0)) if v.get("nb_frames") else None,
                "video_stream": {
                    "dims": f"{v.get('width')}x{v.get('height')}",
                    "fps": v.get("r_frame_rate"),
                    "color_space": v.get("color_space"),
                    "color_primaries": v.get("color_primaries"),
                    "color_transfer": v.get("color_transfer"),
                    "color_range": v.get("color_range"),
                },
                "audio_stream": {
                    "codec": a.get("codec_name"),
                    "sample_rate": a.get("sample_rate"),
                    "channels": a.get("channels"),
                },
                "luma_16_235_sample": luma,
                "loudness_mp4": {
                    "integrated_lufs": input_i,
                    "true_peak_dbtp": input_tp,
                    "lra_lu": loud.get("input_lra"),
                },
                "voice_end_sec": voice_end,
                "min_observed_gap_sec": aud_info.get("min_observed_gap_sec"),
            }

    overall = "FAIL" if defects else ("PASS_WITH_WARNINGS" if warnings else "PASS")
    report = {
        "film_id": pkg.film_id,
        "order_id": order.order_id,
        "child_name": order.child_name,
        "overall_status": overall,
        "defects": defects,
        "warnings": warnings,
        "personalized_clips": clip_reports,
        "frame_grid_png": str(grid_png),
        "master_broadcast_qa": master_qa,
    }
    json_path = order_dir / "qa_report.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        f"# Automated QA Report — `{pkg.film_id}` (`{order.order_id}`)",
        f"- **Overall Status:** **{overall}**",
        f"- **Subject:** `{order.child_name}` (`{order.gender}`)",
        f"- **Frame Grid:** `{grid_png.name}` (full-res `1280×720` PNGs at `0.5s`, `2.0s`, `3.5s` in `qa_frames/`)",
        "",
        "## 1. Defects & Warnings (Defects-First Audit)",
    ]
    if defects:
        md_lines.extend(f"- **DEFECT:** {d}" for d in defects)
    else:
        md_lines.append("- **Defects:** `0` critical defects detected.")
    if warnings:
        md_lines.extend(f"- **WARN:** {w}" for w in warnings)
    else:
        md_lines.append("- **Warnings:** `0` warnings.")

    if master_qa.get("checked"):
        vs = master_qa["video_stream"]
        ld = master_qa["loudness_mp4"]
        lm = master_qa["luma_16_235_sample"]
        md_lines.extend([
            "",
            "## 2. Final Delivery Master Broadcast QA",
            f"- **File:** `{Path(master_qa['file']).name}` (`{master_qa['duration_sec']}s`, `{master_qa['nb_frames']}` frames)",
            f"- **Video:** `{vs['dims']}` @ `{vs['fps']}` | `{vs['color_space']} / {vs['color_primaries']} / {vs['color_transfer']} / {vs['color_range']}`",
            f"- **Luma (`16–235` sample, {lm['sampled_frames']} frames):** `YLOW_min={lm['min_ylow']}`, `YAVG={lm['avg_yavg']}`, `YHIGH_max={lm['max_yhigh']}` (DCT extremes `YMIN={lm['min_ymin']}`, `YMAX={lm['max_ymax']}`, `SATAVG={lm['avg_sat']}`)",
            f"- **Audio:** `{master_qa['audio_stream']['codec']}` `{master_qa['audio_stream']['sample_rate']}Hz` ch=`{master_qa['audio_stream']['channels']}` | **`I={ld['integrated_lufs']} LUFS`** | **`TP={ld['true_peak_dbtp']} dBTP`** | `LRA={ld['lra_lu']} LU`",
            f"- **Narration Sync:** `voice_end={master_qa['voice_end_sec']}s` | `min_gap={master_qa['min_observed_gap_sec']}s`",
        ])

    md_lines.extend([
        "",
        "## 3. Personalized Clip Full-Res Frame Metrics (`0.5s / 2.0s / 3.5s`)",
        "| Clip | Status | Dims / Audio | Dur (s) | Hist Sim (`2.0s`) | Sharpness (`2.0s`) | BG Drift MAE | Notes |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ])
    for cr in clip_reports:
        if "probe" not in cr:
            md_lines.append(f"| {cr['clip_id']} | {cr['status']} | — | — | — | — | — | {', '.join(cr.get('issues', []))} |")
            continue
        pr = cr["probe"]
        f20 = cr["frames"][1] if len(cr["frames"]) > 1 else cr["frames"][0]
        notes = "; ".join(cr["issues"] + cr["warnings"]) or ("vf_override applied" if cr.get("vf_override_applied") else "Clean")
        md_lines.append(
            f"| {cr['clip_id']} | {cr['status']} | `{pr['width']}×{pr['height']}` / `{pr['audio']}` | {pr['duration']} | "
            f"{f20['center_hist_sim']} | {f20['sharpness_lap_var']} | {cr['bg_stability_mae']} | {notes} |"
        )

    md_path = order_dir / "qa_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "overall_status": overall,
        "defects": defects,
        "warnings": warnings,
        "qa_json": str(json_path),
        "qa_md": str(md_path),
        "frame_grid": str(grid_png),
        "master_broadcast_qa": master_qa,
    }
