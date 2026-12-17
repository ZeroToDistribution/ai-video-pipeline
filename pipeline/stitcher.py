"""Automated FFmpeg stitcher & broadcast Rec.709 / -14 LUFS audio-video master renderer."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .package_loader import FilmPackage, NormalizedClip, OrderSpec


def _ffmpeg() -> str:
    return shutil.which("ffmpeg") or "ffmpeg"


def _ffprobe() -> str:
    return shutil.which("ffprobe") or "ffprobe"


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg command failed ({' '.join(cmd[:6])}...):\n{proc.stderr[-1800:]}")
    return proc.stderr


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [_ffprobe(), "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        text=True,
    ).strip()
    return float(out)


def render_personalized_segment(
    clip: NormalizedClip,
    src_mp4: Path,
    out_mp4: Path,
    fps: int,
    width: int,
    height: int,
) -> float:
    """Trim, retime, color-grade, 16-235 legalize, and tag Rec.709 (1-1-1) on a personalized clip."""
    in_sec = clip.in_sec
    src_dur = max(0.2, clip.out_sec - in_sec)
    speed = clip.speed
    target_dur = src_dur / speed

    vf_parts: list[str] = []
    if clip.vf_override:
        vf_parts.append(clip.vf_override)
    else:
        vf_parts.append(
            f"scale={width}:{height}:force_original_aspect_ratio=increase:out_color_matrix=bt709:out_range=tv,"
            f"crop={width}:{height}"
        )

    if abs(speed - 1.0) > 0.005:
        vf_parts.append(f"setpts={1.0 / speed:.6f}*PTS")

    if clip.optical_flow and speed <= 0.45:
        vf_parts.append(f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=obmc:me=epzs")
    else:
        vf_parts.append(f"fps={fps}")

    if clip.grade_vf:
        vf_parts.append(clip.grade_vf)

    vf_parts.extend([
        "scale=out_color_matrix=bt709:out_range=tv",
        "format=yuv420p",
        "limiter=min=16:max=235:planes=1",
    ])
    if clip.fade_in_sec > 0:
        vf_parts.append(f"fade=t=in:st=0:d={clip.fade_in_sec:.2f}")
    if clip.fade_out_sec > 0:
        vf_parts.append(f"fade=t=out:st={max(0.0, target_dur - clip.fade_out_sec):.2f}:d={clip.fade_out_sec:.2f}")

    vf_parts.append("setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")

    cmd = [
        _ffmpeg(),
        "-y",
        "-v",
        "error",
        "-ss",
        f"{in_sec:.3f}",
        "-t",
        f"{src_dur:.3f}",
        "-i",
        str(src_mp4),
        "-vf",
        ",".join(vf_parts),
        "-an",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-preset",
        "veryfast",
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
        "-t",
        f"{target_dur:.3f}",
        str(out_mp4),
    ]
    _run(cmd)
    return probe_duration(out_mp4)


def stitch_video_with_dissolves(
    seg_paths: list[Path],
    dissolves: list[float],
    out_video: Path,
    fps: int,
    tmp_dir: Path,
) -> list[tuple[float, float]]:
    """Concat contiguous Act blocks via -c copy and apply xfade only across Act dissolve seams."""
    seg_durs = [probe_duration(p) for p in seg_paths]

    block_indices: list[list[int]] = [[0]]
    block_dissolves: list[float] = []
    for i in range(1, len(seg_paths)):
        if dissolves[i] > 0.0:
            block_dissolves.append(dissolves[i])
            block_indices.append([i])
        else:
            block_indices[-1].append(i)

    block_files: list[Path] = []
    block_durs: list[float] = []
    for b_idx, idxs in enumerate(block_indices):
        bf = tmp_dir / f"scene_block_{b_idx}.mp4"
        if len(idxs) == 1:
            shutil.copy2(seg_paths[idxs[0]], bf)
        else:
            clist = tmp_dir / f"concat_{b_idx}.txt"
            clist.write_text("\n".join(f"file '{seg_paths[i].as_posix()}'" for i in idxs) + "\n", encoding="utf-8")
            _run([_ffmpeg(), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(clist), "-c", "copy", str(bf)])
        block_files.append(bf)
        block_durs.append(probe_duration(bf))

    if len(block_files) == 1:
        shutil.copy2(block_files[0], out_video)
    else:
        cmd = [_ffmpeg(), "-y", "-v", "error"]
        for bf in block_files:
            cmd += ["-i", str(bf)]
        fc = []
        prev_lbl = "[0:v]"
        acc_dur = block_durs[0]
        for j in range(1, len(block_files)):
            d = block_dissolves[j - 1]
            off = acc_dur - d
            out_lbl = f"[v{j}]" if j < len(block_files) - 1 else "[vpre]"
            fc.append(f"{prev_lbl}[{j}:v]xfade=transition=fade:duration={d:.3f}:offset={off:.4f}{out_lbl}")
            prev_lbl = out_lbl
            acc_dur = acc_dur + block_durs[j] - d
        fc.append(
            "[vpre]limiter=min=16:max=235:planes=1,"
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv,"
            "format=yuv420p[vout]"
        )
        cmd += [
            "-filter_complex",
            ";".join(fc),
            "-map",
            "[vout]",
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-preset",
            "medium",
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
            str(out_video),
        ]
        _run(cmd)

    # Reconstruct per-clip timeline spans matching the stitched blocks
    spans: list[tuple[float, float]] = []
    cur = 0.0
    for d, diss in zip(seg_durs, dissolves):
        if diss > 0.0 and cur > 0.0:
            cur -= diss
        spans.append((cur, d))
        cur += d
    return spans


def build_broadcast_audio_master(
    pkg: FilmPackage,
    narration_plan: dict[str, Any],
    clip_spans: list[tuple[float, float]],
    total_video_dur: float,
    order_dir: Path,
    tmp_dir: Path,
) -> dict[str, Any]:
    """Place narration stems, duck bus_M_and_E_48k.wav, and run two-pass -14 LUFS / -1.5 dBTP loudnorm."""
    audio_map = {item["clip_id"]: item for item in narration_plan["clip_audio_map"]}
    uses_pre_tightened_stems = pkg.narration_tempo_default > 1.005

    dia_cmd = [
        _ffmpeg(),
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-t",
        f"{total_video_dur:.4f}",
        "-i",
        "anullsrc=r=48000:cl=stereo",
    ]
    dia_filters: list[str] = []
    dia_labels: list[str] = ["[0:a]"]

    voice_cursor = 0.0
    min_observed_gap = 99.0
    placements: list[dict[str, Any]] = []
    in_idx = 1

    for clip, (v_start, v_dur) in zip(pkg.clips, clip_spans):
        cid = clip.clip_id
        info = audio_map.get(cid, {})
        stem_str = info.get("stem_path")
        if not stem_str:
            placements.append({"clip_id": cid, "v_start": round(v_start, 3), "v_dur": round(v_dur, 3), "voice_start": None})
            continue

        stem_path = Path(stem_str)
        stem_dur = float(info.get("dur_sec") or probe_duration(stem_path))
        a_off = float(info.get("audio_offset_sec", clip.audio_offset_sec))

        desired = max(0.0, v_start + a_off)
        vs = max(desired, voice_cursor + pkg.min_voice_gap_sec) if voice_cursor > 0.0 else desired
        if voice_cursor > 0.0:
            min_observed_gap = min(min_observed_gap, vs - voice_cursor)

        delay_ms = max(0, int(round(vs * 1000)))
        dia_cmd += ["-i", str(stem_path)]

        if uses_pre_tightened_stems:
            chain = f"[{in_idx}:a]adelay={delay_ms}|{delay_ms}[d{in_idx}]"
            effective_dur = stem_dur
        else:
            avail = v_dur - a_off - 0.25
            atempo = 1.0
            if stem_dur > avail and avail > 1.0:
                atempo = min(1.12, stem_dur / avail)
            effective_dur = stem_dur / atempo
            parts = [f"[{in_idx}:a]highpass=f=85"]
            if atempo > 1.005:
                parts.append(f"atempo={atempo:.4f}")
            parts.append("acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120")
            parts.append(f"adelay={delay_ms}|{delay_ms}[d{in_idx}]")
            chain = ",".join(parts)

        dia_filters.append(chain)
        dia_labels.append(f"[d{in_idx}]")
        voice_cursor = vs + effective_dur
        placements.append({
            "clip_id": cid,
            "v_start": round(v_start, 3),
            "v_dur": round(v_dur, 3),
            "voice_start": round(vs, 3),
            "voice_end": round(voice_cursor, 3),
        })
        in_idx += 1

    if voice_cursor > total_video_dur:
        raise RuntimeError(
            f"Narration truncation detected: voice_end={voice_cursor:.2f}s > video_dur={total_video_dur:.2f}s"
        )

    dia_bus = tmp_dir / "bus_dia_48k.wav"
    if dia_filters:
        dia_fc = (
            ";".join(dia_filters)
            + f";{''.join(dia_labels)}amix=inputs={len(dia_labels)}:duration=first:normalize=0,atrim=0:{total_video_dur:.4f}[dout]"
        )
    else:
        dia_fc = f"[0:a]atrim=0:{total_video_dur:.4f}[dout]"
    dia_cmd += ["-filter_complex", dia_fc, "-map", "[dout]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", str(dia_bus)]
    _run(dia_cmd)

    # Sidechain duck reusable M&E bed under narration
    mixed_wav = tmp_dir / "mixed_bed_48k.wav"
    if uses_pre_tightened_stems:
        duck_fc = (
            f"[0:a]apad=whole_dur={total_video_dur:.4f},atrim=0:{total_video_dur:.4f}[me];"
            f"[1:a]volume=+1.5dB,asplit=2[vo_sc][vo_mix];"
            f"[me][vo_sc]sidechaincompress=threshold=0.015:ratio=3.0:attack=25:release=450:knee=4[me_duck];"
            f"[me_duck][vo_mix]amix=inputs=2:duration=first:normalize=0,atrim=0:{total_video_dur:.4f}[mix]"
        )
    else:
        duck_fc = (
            f"[0:a]apad=whole_dur={total_video_dur:.4f},atrim=0:{total_video_dur:.4f}[me];"
            f"[1:a]asplit=2[vo_sc][vo_mix];"
            f"[me][vo_sc]sidechaincompress=threshold=0.02:ratio=3.5:attack=35:release=380:makeup=1[me_duck];"
            f"[me_duck][vo_mix]amix=inputs=2:duration=first:normalize=0,atrim=0:{total_video_dur:.4f}[mix]"
        )
    _run([
        _ffmpeg(), "-y", "-v", "error",
        "-i", str(pkg.me_bed_path), "-i", str(dia_bus),
        "-filter_complex", duck_fc, "-map", "[mix]",
        "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", str(mixed_wav),
    ])

    # Two-pass linear loudnorm targeting -14.0 LUFS / <= -1.5 dBTP post-AAC
    target_i = pkg.target_lufs
    wav_tp = min(-1.8, pkg.wav_true_peak_ceiling_dbtp)
    p1_err = _run([
        _ffmpeg(), "-hide_banner", "-i", str(mixed_wav),
        "-af", f"loudnorm=I={target_i}:TP={wav_tp}:LRA=9.0:print_format=json",
        "-f", "null", "-",
    ])
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1_err, re.S)
    if not m:
        raise RuntimeError(f"Could not parse loudnorm pass-1 stats:\n{p1_err[-600:]}")
    stats = json.loads(m.group(0))

    master_wav = order_dir / "master_mix_14lufs_48k.wav"
    af_p2 = (
        f"loudnorm=I={target_i}:TP={wav_tp}:LRA=9.0:linear=true:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']},"
        f"alimiter=limit=-1.8dB:attack=2:release=40:level=disabled,"
        f"afade=t=out:st={max(0.0, total_video_dur - 1.2):.3f}:d=1.2,"
        f"aformat=sample_fmts=s32:sample_rates=48000:channel_layouts=stereo"
    )
    _run([_ffmpeg(), "-y", "-v", "error", "-i", str(mixed_wav), "-af", af_p2, "-c:a", "pcm_s24le", str(master_wav)])

    p2_err = _run([
        _ffmpeg(), "-hide_banner", "-i", str(master_wav),
        "-af", "loudnorm=I=-14.0:TP=-1.5:LRA=9.0:print_format=json",
        "-f", "null", "-",
    ])
    m2 = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p2_err, re.S)
    wav_stats = json.loads(m2.group(0)) if m2 else stats

    return {
        "master_wav": str(master_wav),
        "voice_end_sec": round(voice_cursor, 3),
        "min_observed_gap_sec": round(min_observed_gap if min_observed_gap < 90 else 0.0, 3),
        "wav_loudness": wav_stats,
        "placements": placements,
    }


def stitch_delivery_mp4(
    pkg: FilmPackage,
    order: OrderSpec,
    personalized_videos: dict[str, Path],
    card_videos: dict[str, Path],
    narration_plan: dict[str, Any],
    order_dir: Path,
) -> dict[str, Any]:
    """Assemble pregraded Evergreen + graded Personalized + bt709 Cards + M&E/Narration -> delivery MP4."""
    delivery_mp4 = order_dir / f"{pkg.film_id}_{order.slug}_master_rec709_14lufs.mp4"

    with tempfile.TemporaryDirectory(prefix=f"srs_stitch_{order.slug}_") as tmp:
        tmp_dir = Path(tmp)
        seg_paths: list[Path] = []
        dissolves: list[float] = []

        for idx, clip in enumerate(pkg.clips):
            cid = clip.clip_id
            dissolves.append(clip.dissolve_in_sec)

            if clip.slot_type == "evergreen":
                assert clip.evergreen_file is not None
                seg_paths.append(clip.evergreen_file)
            elif clip.slot_type == "card":
                cpath = card_videos.get(cid)
                if not cpath or not cpath.is_file():
                    raise FileNotFoundError(f"Missing rendered card video for {cid}")
                seg_paths.append(cpath)
            elif clip.slot_type == "personalized":
                src_p = personalized_videos.get(cid)
                if not src_p or not src_p.is_file():
                    raise FileNotFoundError(f"Missing personalized video for {cid}")
                out_seg = tmp_dir / f"{idx:02d}_{cid}_graded.mp4"
                render_personalized_segment(clip, src_p, out_seg, pkg.fps, pkg.width, pkg.height)
                seg_paths.append(out_seg)
            else:
                raise ValueError(f"Unknown slot_type {clip.slot_type}")

        silent_master = tmp_dir / "silent_master_rec709.mp4"
        clip_spans = stitch_video_with_dissolves(seg_paths, dissolves, silent_master, pkg.fps, tmp_dir)
        total_video_dur = probe_duration(silent_master)

        audio_info = build_broadcast_audio_master(pkg, narration_plan, clip_spans, total_video_dur, order_dir, tmp_dir)

        _run([
            _ffmpeg(), "-y", "-v", "error",
            "-i", str(silent_master), "-i", audio_info["master_wav"],
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2",
            "-shortest", "-movflags", "+faststart",
            str(delivery_mp4),
        ])

    final_dur = probe_duration(delivery_mp4)
    return {
        "delivery_mp4": str(delivery_mp4),
        "duration_sec": round(final_dur, 3),
        "size_mb": round(delivery_mp4.stat().st_size / (1024 * 1024), 2),
        "audio_info": audio_info,
    }
