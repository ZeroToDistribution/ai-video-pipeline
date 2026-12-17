#!/usr/bin/env python3
"""
Shot/Reverse-Shot AI Video Automated Fulfillment Worker.
Driven strictly by <films_dir>/<film_id>/film_manifest.json.

Examples:
  # 1. Pure $0 dry-run plan verification (no API calls, no stitch):
  python3 -m pipeline.fulfill_order --order examples/sample_order.json --films-dir ./films --dry-run

  # 2. Full $0 end-to-end mock stitch + QA verification using local sample clips:
  python3 -m pipeline.fulfill_order --order examples/sample_order.json --films-dir ./films --dry-run --mock-stitch --mock-assets ./mock_assets.json

  # 3. Single-slot live parity test (hard-capped at 1 clip, skips audio API):
  python3 -m pipeline.fulfill_order --order examples/sample_order.json --films-dir ./films --slot S02 --max-clips 1 --skip-audio-api
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .card_renderer import render_story_cards
from .narration_runner import resolve_all_narration_stems
from .package_loader import ROOT_DIR, load_dotenv, load_film_package, load_order
from .photo_crop import cleanup_expired_source_photos, crop_child_photo
from .qa_gate import run_qa_gate
from .stitcher import stitch_delivery_mp4
from .video_runner import run_personalized_video_slots


DEFAULT_ORDERS_ROOT = ROOT_DIR / "output" / "orders"


def _resolve_mock_assets(order_film_id: str, mock_manifest_path: Path | None) -> tuple[dict[str, Path], dict[str, Path], bool]:
    if mock_manifest_path is None:
        cand = sorted((ROOT_DIR / "examples").glob(f"mock_assets_{order_film_id}*.json"))
        if not cand:
            raise FileNotFoundError(
                f"--mock-stitch requested without --mock-assets and no examples/mock_assets_{order_film_id}*.json found"
            )
        mock_manifest_path = cand[0]
    raw = json.loads(mock_manifest_path.read_text(encoding="utf-8"))
    videos = {k: (ROOT_DIR / v if not Path(v).is_absolute() else Path(v)) for k, v in raw.get("videos", {}).items()}
    audio = {k: (ROOT_DIR / v if not Path(v).is_absolute() else Path(v)) for k, v in raw.get("audio", {}).items()}
    already_tightened = bool(raw.get("audio_already_tightened", False))
    return videos, audio, already_tightened


def run_fulfillment(
    order_path: Path,
    films_dir: Path,
    output_dir: Path | None,
    dry_run: bool,
    mock_stitch: bool,
    mock_assets_path: Path | None,
    max_clips: int,
    allow_reroll: bool,
    workers: int,
    slot_filter: str | None,
    skip_video_api: bool,
    skip_audio_api: bool,
    video_provider: str = "segmind",
) -> dict[str, Any]:
    """Execute end-to-end Shot/Reverse-Shot fulfillment for a single order JSON."""
    load_dotenv()
    order = load_order(order_path)
    pkg = load_film_package(order.film_id, films_dir=films_dir)

    order_dir = output_dir or (DEFAULT_ORDERS_ROOT / order.order_id)
    order_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Fulfillment [{pkg.film_id}] | Order: {order.order_id} | Subject: {order.child_name} ({order.gender}) ===",
        flush=True,
    )
    print(
        f"    Mode: {'DRY-RUN (0 paid API calls)' if dry_run else 'LIVE'} | Mock stitch: {mock_stitch} | Output: {order_dir}",
        flush=True,
    )

    # 1. Auto-crop single subject 600x600 + EXIF strip + COPPA/PIPEDA cleanup receipt
    raw_child = order.raw_order.get("child")
    storage_key = raw_child.get("photoKey") if isinstance(raw_child, dict) else None
    crop_info = crop_child_photo(
        photo_path=order.photo_path,
        order_dir=order_dir,
        order_id=order.order_id,
        retention_hours=order.retention_hours,
        delete_source_after_crop=order.delete_source_after_crop if not dry_run else False,
        storage_photo_key=storage_key,
    )
    child_crop_path = Path(crop_info["cropped_path"])
    print(
        f"[1/6] Photo crop 600x600: backend={crop_info['detector_backend']} "
        f"faces={crop_info['faces_detected']} excluded={crop_info['other_faces_excluded']} "
        f"bleed_warn={crop_info['multi_face_bleed_warning']}",
        flush=True,
    )

    mock_videos: dict[str, Path] | None = None
    mock_audio: dict[str, Path] | None = None
    mock_tight = False
    if mock_stitch:
        mock_videos, mock_audio, mock_tight = _resolve_mock_assets(pkg.film_id, mock_assets_path)

    # 2. Personalized multi-reference video slots (Segmind default, Fal.ai, or ModelArk)
    video_res = run_personalized_video_slots(
        pkg=pkg,
        order=order,
        child_crop_path=child_crop_path,
        order_dir=order_dir,
        dry_run=dry_run or skip_video_api,
        max_clips=max_clips,
        allow_reroll=allow_reroll,
        workers=workers,
        slot_filter=slot_filter,
        mock_clips=mock_videos,
        video_provider=video_provider,
    )
    print(
        f"[2/6] Personalized video slots: mode={video_res['mode']} provider={video_res['provider']} "
        f"api_calls={video_res['api_calls']} ready={len(video_res['clip_paths'])}/{pkg.manifest['counts']['personalized_video']}",
        flush=True,
    )

    # 3. ElevenLabs {name} narration + neutral/he/she Evergreen stem selection
    nar_res = resolve_all_narration_stems(
        pkg=pkg,
        order=order,
        order_dir=order_dir,
        dry_run=dry_run or skip_audio_api,
        allow_reroll=allow_reroll,
        mock_audio=mock_audio,
        mock_already_tightened=mock_tight,
    )
    sc = nar_res["stem_counts"]
    print(
        f"[3/6] Narration stems: neutral={sc['neutral']} he={sc['pronoun_he']} she={sc['pronoun_she']} "
        f"personalized={sc['personalized']} ({nar_res['total_personalized_chars']} chars, api_calls={nar_res['api_calls']})",
        flush=True,
    )

    # 4. Programmatic Opening Title + Closing Dedication cards (bt709 16-235)
    card_durations: dict[str, float] = {}
    audio_by_cid = {x["clip_id"]: x for x in nar_res["clip_audio_map"]}
    for c in pkg.clips:
        if c.slot_type == "card":
            base_dur = max(0.5, c.out_sec - c.in_sec)
            if c.card_kind == "dedication":
                a_info = audio_by_cid.get(c.clip_id, {})
                spoken_dur = float(a_info.get("dur_sec", 0.0))
                if spoken_dur > 0.0:
                    needed = float(a_info.get("audio_offset_sec", c.audio_offset_sec)) + spoken_dur + 1.40
                    base_dur = max(base_dur, needed)
            card_durations[c.clip_id] = round(base_dur, 2)

    card_videos = render_story_cards(pkg=pkg, order=order, order_dir=order_dir, card_durations=card_durations)
    print(f"[4/6] Programmatic cards rendered: {', '.join(f'{k}={card_durations[k]}s' for k in card_videos)}", flush=True)

    # 5. FFmpeg Stitch & Broadcast -14 LUFS / -1.5 dBTP Master
    pers_video_paths = {k: Path(v) for k, v in video_res["clip_paths"].items()}
    all_pers_ready = len(pers_video_paths) == pkg.manifest["counts"]["personalized_video"]
    all_nar_ready = all(
        (x["stem_path"] is not None) for x in nar_res["clip_audio_map"] if x["audio_slot_type"] != "none"
    )

    stitch_info: dict[str, Any] | None = None
    qa_info: dict[str, Any] | None = None

    if (not dry_run and not skip_video_api and not skip_audio_api) or (mock_stitch and all_pers_ready and all_nar_ready):
        print("[5/6] Stitching broadcast Rec.709 (1-1-1) + -14 LUFS / -1.5 dBTP delivery MP4...", flush=True)
        stitch_info = stitch_delivery_mp4(
            pkg=pkg,
            order=order,
            personalized_videos=pers_video_paths,
            card_videos=card_videos,
            narration_plan=nar_res,
            order_dir=order_dir,
        )
        print(
            f"      Delivered: {Path(stitch_info['delivery_mp4']).name} "
            f"({stitch_info['duration_sec']}s, {stitch_info['size_mb']} MB, "
            f"voice_end={stitch_info['audio_info']['voice_end_sec']}s)",
            flush=True,
        )

        print("[6/6] Running automated full-res Frame, Likeness & Broadcast QA gate...", flush=True)
        qa_info = run_qa_gate(
            pkg=pkg,
            order=order,
            child_crop_path=child_crop_path,
            personalized_videos=pers_video_paths,
            stitch_info=stitch_info,
            order_dir=order_dir,
            mock_mode=mock_stitch,
        )
        print(
            f"      QA Result: {qa_info['overall_status']} | Defects={len(qa_info['defects'])} | Warnings={len(qa_info['warnings'])}",
            flush=True,
        )
    else:
        if pers_video_paths:
            print("[5/6] Stitch skipped (dry-run plan mode or single-slot parity mode); running partial frame QA...", flush=True)
            qa_info = run_qa_gate(
                pkg=pkg,
                order=order,
                child_crop_path=child_crop_path,
                personalized_videos=pers_video_paths,
                stitch_info=None,
                order_dir=order_dir,
                mock_mode=mock_stitch,
            )
            print(
                f"[6/6] Partial QA Result: {qa_info['overall_status']} | Defects={len(qa_info['defects'])} | Warnings={len(qa_info['warnings'])}",
                flush=True,
            )
        else:
            print("[5/6] Stitch skipped (dry-run validation only; pass --mock-stitch for $0 end-to-end FFmpeg test).", flush=True)
            print("[6/6] QA skipped (no personalized MP4s staged; plan validated).", flush=True)

    coppa_sweep = cleanup_expired_source_photos(DEFAULT_ORDERS_ROOT, dry_run=True)

    summary = {
        "order": {
            "order_id": order.order_id,
            "film_id": pkg.film_id,
            "child_name": order.child_name,
            "gender": order.gender,
            "pronunciation": order.pronunciation,
        },
        "dry_run": dry_run,
        "mock_stitch": mock_stitch,
        "crop": crop_info,
        "video": video_res,
        "narration": {
            "mode": nar_res["mode"],
            "api_calls": nar_res["api_calls"],
            "total_personalized_chars": nar_res["total_personalized_chars"],
            "stem_counts": nar_res["stem_counts"],
            "plan_path": str(order_dir / "tts_dryrun_plan.json"),
        },
        "cards": {k: str(v) for k, v in card_videos.items()},
        "card_durations": card_durations,
        "stitch": stitch_info,
        "qa": qa_info,
        "coppa_sweep_preview": coppa_sweep,
    }
    summary_path = order_dir / "fulfillment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Summary written: {summary_path}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Shot/Reverse-Shot AI Video Automated Fulfillment Worker")
    ap.add_argument("--order", type=Path, help="Path to order JSON")
    ap.add_argument("--films-dir", type=Path, default=ROOT_DIR / "films", help="Root directory containing <film_id>/ packages")
    ap.add_argument("--output-dir", type=Path, default=None, help="Output directory for this order's artifacts")
    ap.add_argument("--dry-run", action="store_true", help="Zero paid API calls; validate manifest/crop/payloads/cards")
    ap.add_argument("--mock-stitch", action="store_true", help="Use local sample clips/stems to test full stitch + QA at $0")
    ap.add_argument("--mock-assets", type=Path, default=None, help="Optional JSON mapping mock personalized video/audio paths")
    ap.add_argument("--max-clips", type=int, default=6, help="Hard stop-loss cap on video API submissions (default: 6)")
    ap.add_argument("--slot", default=None, help="Comma-separated personalized clip_id filter (e.g., S02 for 1-clip parity test)")
    ap.add_argument("--allow-reroll", action="store_true", help="Allow overwriting existing generated clip/audio (disables 1-roll guard)")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent video API workers (default: 4)")
    ap.add_argument(
        "--video-provider",
        choices=["segmind", "fal", "modelark"],
        default="segmind",
        help="Personalized video provider (default: segmind)",
    )
    ap.add_argument("--skip-video-api", action="store_true", help="Skip live video API calls (keep dry-run for video stage)")
    ap.add_argument("--skip-audio-api", action="store_true", help="Skip live ElevenLabs TTS calls (keep dry-run for audio stage)")
    ap.add_argument("--cleanup-expired", action="store_true", help="Run COPPA/PIPEDA expired intake photo cleanup sweeper")
    args = ap.parse_args(argv)

    if args.cleanup_expired and not args.order:
        res = cleanup_expired_source_photos(DEFAULT_ORDERS_ROOT, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0

    if not args.order:
        ap.error("--order is required unless running --cleanup-expired alone")

    summary = run_fulfillment(
        order_path=args.order,
        films_dir=args.films_dir,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        mock_stitch=args.mock_stitch,
        mock_assets_path=args.mock_assets,
        max_clips=args.max_clips,
        allow_reroll=args.allow_reroll,
        workers=args.workers,
        slot_filter=args.slot,
        skip_video_api=args.skip_video_api,
        skip_audio_api=args.skip_audio_api,
        video_provider=args.video_provider,
    )
    if args.cleanup_expired:
        res = cleanup_expired_source_photos(DEFAULT_ORDERS_ROOT, dry_run=args.dry_run)
        print("Privacy Cleanup Sweeper:", json.dumps(res, indent=2))

    qa = summary.get("qa")
    if qa and qa.get("overall_status") == "FAIL":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
