"""Self-contained $0 dry-run & synthetic FFmpeg stitch/QA tests for the Shot/Reverse-Shot pipeline."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import tempfile
import unittest
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageDraw

import pipeline
from pipeline.card_renderer import render_story_cards
from pipeline.fulfill_order import run_fulfillment
from pipeline.modelark_runner import build_modelark_payload  # verifies compatibility shim
from pipeline.narration_runner import render_narration_text, resolve_all_narration_stems
from pipeline.package_loader import OrderSpec, load_film_package, load_order
from pipeline.photo_crop import cleanup_expired_source_photos, crop_child_photo
from pipeline.video_runner import (
    build_fal_payload,
    build_segmind_payload,
    render_personalized_prompt,
    run_personalized_video_slots,
    validate_prompt_and_refs,
)


def _write_tone_wav(path: Path, duration_sec: float = 1.5, freq_hz: float = 220.0, amp: float = 0.12) -> None:
    """Write a clean 48kHz stereo 16-bit PCM WAV fixture with a soft sine tone."""
    sr = 48000
    n_frames = int(round(sr * duration_sec))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_frames):
            fade = min(1.0, i / 1200.0, (n_frames - 1 - i) / 1200.0)
            val = int(round(32767 * amp * fade * math.sin(2.0 * math.pi * freq_hz * i / sr)))
            frames += struct.pack("<hh", val, val)
        wf.writeframes(bytes(frames))


def _write_textured_png(path: Path, size: tuple[int, int], base_rgb: tuple[int, int, int]) -> None:
    """Write a crisp synthetic PNG with deterministic geometric detail (passes sharpness checks)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, base_rgb)
    draw = ImageDraw.Draw(img)
    w, h = size
    for step in range(24, min(w, h) // 2, 24):
        shade = tuple(max(24, min(220, c + ((step // 24) % 2 * 28 - 14))) for c in base_rgb)
        draw.rectangle([step, step, w - step, h - step], outline=shade, width=3)
    draw.ellipse([w // 3, h // 5, 2 * w // 3, 3 * h // 5], fill=(170, 155, 145), outline=(90, 80, 75), width=4)
    img.save(path, format="PNG")


def _encode_synthetic_mp4(png_path: Path, out_mp4: Path, duration_sec: float = 4.0, fps: int = 24) -> None:
    """Encode a TV-legal Rec.709 (1-1-1) silent 1280x720 MP4 fixture using FFmpeg."""
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        "scale=1280:720:flags=lanczos:in_range=full:out_range=tv:in_color_matrix=bt709:out_color_matrix=bt709,"
        f"fps={fps},format=yuv420p,limiter=min=16:max=235:planes=1,"
        "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
    )
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error",
            "-loop", "1", "-framerate", str(fps), "-t", f"{duration_sec:.3f}",
            "-i", str(png_path),
            "-vf", vf,
            "-c:v", "libx264", "-profile:v", "high", "-preset", "ultrafast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-r", str(fps), "-video_track_timescale", "12288", "-an",
            str(out_mp4),
        ],
        check=True,
    )


def _build_synthetic_film_package(films_dir: Path, film_id: str = "sample_holiday_short") -> Path:
    """Create a complete, minimal runnable film package inside a temporary directory."""
    pkg_dir = films_dir / film_id
    (pkg_dir / "evergreen_pregraded").mkdir(parents=True, exist_ok=True)
    (pkg_dir / "templates").mkdir(parents=True, exist_ok=True)
    (pkg_dir / "audio" / "narration_neutral").mkdir(parents=True, exist_ok=True)
    (pkg_dir / "audio" / "narration_he").mkdir(parents=True, exist_ok=True)
    (pkg_dir / "audio" / "narration_she").mkdir(parents=True, exist_ok=True)
    (pkg_dir / "cards").mkdir(parents=True, exist_ok=True)

    # Synthetic templates & card backgrounds
    tpl_png = pkg_dir / "templates" / "tpl_S02_mannequin.png"
    _write_textured_png(tpl_png, (1280, 720), (65, 85, 110))
    _write_textured_png(pkg_dir / "cards" / "title_bg.png", (1280, 720), (40, 58, 86))
    _write_textured_png(pkg_dir / "cards" / "dedication_bg.png", (1280, 720), (48, 62, 92))

    # Synthetic pre-graded evergreen clips
    ev1_png = pkg_dir / "evergreen_pregraded" / "_tmp_s01.png"
    ev3_png = pkg_dir / "evergreen_pregraded" / "_tmp_s03.png"
    _write_textured_png(ev1_png, (1280, 720), (50, 80, 72))
    _write_textured_png(ev3_png, (1280, 720), (88, 70, 56))
    _encode_synthetic_mp4(ev1_png, pkg_dir / "evergreen_pregraded" / "01_S01_evergreen.mp4", duration_sec=4.0)
    _encode_synthetic_mp4(ev3_png, pkg_dir / "evergreen_pregraded" / "03_S03_evergreen.mp4", duration_sec=4.0)
    ev1_png.unlink()
    ev3_png.unlink()

    # Synthetic 48kHz audio stems & M&E bed
    _write_tone_wav(pkg_dir / "audio" / "bus_M_and_E_48k.wav", duration_sec=28.0, freq_hz=180.0, amp=0.08)
    _write_tone_wav(pkg_dir / "audio" / "narration_neutral" / "S01_evergreen.wav", duration_sec=1.6, freq_hz=320.0, amp=0.22)
    _write_tone_wav(pkg_dir / "audio" / "narration_he" / "S03_he.wav", duration_sec=1.6, freq_hz=340.0, amp=0.22)
    _write_tone_wav(pkg_dir / "audio" / "narration_she" / "S03_she.wav", duration_sec=1.6, freq_hz=360.0, amp=0.22)

    manifest = {
        "schema_version": "1.0",
        "film_id": film_id,
        "title": "The Lantern in the Snow",
        "fps": 24,
        "resolution": {"width": 1280, "height": 720},
        "expected_runtime_sec": 22.0,
        "expected_total_frames": 528,
        "counts": {
            "total_clips": 5,
            "evergreen_pregraded": 2,
            "personalized_video": 1,
            "programmatic_cards": 2,
            "audio_neutral": 1,
            "audio_pronoun_he": 1,
            "audio_pronoun_she": 1,
            "audio_personalized": 3,
        },
    }
    (pkg_dir / "film_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Reuse the sanitized example JSON configs
    examples_pkg = Path(__file__).resolve().parent.parent / "examples" / "sample_film_package"
    shutil.copy2(examples_pkg / "edl.json", pkg_dir / "edl.json")
    shutil.copy2(examples_pkg / "templates" / "prompts.json", pkg_dir / "templates" / "prompts.json")
    shutil.copy2(examples_pkg / "audio" / "personalized_lines.json", pkg_dir / "audio" / "personalized_lines.json")
    shutil.copy2(examples_pkg / "cards" / "card_spec.json", pkg_dir / "cards" / "card_spec.json")
    return pkg_dir


class TestShotReverseShotPipelineDryRun(unittest.TestCase):
    def test_package_exports_and_sample_manifest_valid_json(self) -> None:
        self.assertIn("video_runner", pipeline.__all__)
        self.assertIn("qa_gate", pipeline.__all__)

        repo_root = Path(__file__).resolve().parent.parent
        sample_manifest = json.loads((repo_root / "examples" / "sample_film_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(sample_manifest["film_id"], "sample_holiday_short")
        self.assertEqual(sample_manifest["counts"]["personalized_video"], 6)
        self.assertEqual(sample_manifest["counts"]["evergreen_pregraded"], 22)

    def test_manifest_prompt_guardrails_and_all_video_providers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            films_dir = td_p / "films"
            _build_synthetic_film_package(films_dir)
            pkg = load_film_package("sample_holiday_short", films_dir=films_dir)

            self.assertEqual(pkg.fps, 24)
            self.assertEqual(len(pkg.clips), 5)
            self.assertEqual(len(pkg.prompt_slots), 1)
            self.assertEqual(len(pkg.personalized_lines), 3)

            crop = td_p / "subject_crop.png"
            _write_textured_png(crop, (600, 600), (185, 145, 125))

            for gender, expect_noun, expect_poss, expect_dir in (
                ("boy", "boy", "his", "narration_he"),
                ("girl", "girl", "her", "narration_she"),
            ):
                order = OrderSpec(
                    order_id=f"ORDER-{gender.upper()}",
                    film_id="sample_holiday_short",
                    child_name="Alex",
                    gender=gender,
                    photo_path=crop,
                    dedication_body="For Alex, keep exploring every day.",
                    dedication_signature="Love, Sam.",
                    pronunciation="AL-eks",
                )
                slot = pkg.prompt_slots["S02"]
                prompt = render_personalized_prompt(slot.prompt_template, order)
                self.assertNotIn("{", prompt)
                self.assertIn(expect_noun, prompt)
                validate_prompt_and_refs(slot, prompt, crop)

                # Verify banned stylization regression guard triggers properly
                with self.assertRaises(ValueError):
                    validate_prompt_and_refs(slot, prompt + " in pixar style", crop)

                # Verify redacted payloads across all 3 supported providers
                seg_p = build_segmind_payload(slot, prompt, crop, redact_images=True)
                fal_p = build_fal_payload(slot, prompt, crop, redact_images=True)
                ark_p = build_modelark_payload(slot, prompt, crop, slot.model, redact_images=True)
                self.assertEqual(seg_p["duration"], 4)
                self.assertFalse(seg_p["generate_audio"])
                self.assertEqual(len(seg_p["reference_images"]), 2)
                self.assertEqual(fal_p["task"], "reference")
                self.assertEqual(len(ark_p["content"]), 3)

                # Verify dry-run narration stem selection & phonetic override
                nar = resolve_all_narration_stems(pkg, order, td_p / f"nar_{gender}", dry_run=True)
                self.assertEqual(nar["api_calls"], 0)
                self.assertEqual(nar["stem_counts"]["neutral"], 1)
                self.assertEqual(nar["stem_counts"]["personalized"], 3)
                if gender == "boy":
                    self.assertEqual(nar["stem_counts"]["pronoun_he"], 1)
                    self.assertEqual(nar["stem_counts"]["pronoun_she"], 0)
                else:
                    self.assertEqual(nar["stem_counts"]["pronoun_she"], 1)
                    self.assertEqual(nar["stem_counts"]["pronoun_he"], 0)

                s02_line = next(x for x in nar["personalized_lines"] if x["clip_id"] == "S02")
                self.assertIn(f"on {expect_poss} coat", s02_line["text"])
                s99_line = next(x for x in nar["personalized_lines"] if x["clip_id"] == "S99")
                self.assertTrue(s99_line["text"].startswith("For AL-eks, keep exploring every day."))

                swaps = [x for x in nar["clip_audio_map"] if x["audio_slot_type"] == "pronoun_swap"]
                self.assertEqual(len(swaps), 1)
                self.assertIn(expect_dir, swaps[0]["stem_path"])

    def test_storefront_order_adapter_and_privacy_cleanup_hook(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            orders_root = td_p / "orders"
            sample_photo = td_p / "upload.png"
            _write_textured_png(sample_photo, (900, 700), (200, 160, 140))

            storefront_json = td_p / "storefront_order.json"
            storefront_json.write_text(
                json.dumps({
                    "id": "ORDER-0042",
                    "story": "holiday",
                    "child": {
                        "name": "Jordan",
                        "pronunciation": "JOR-duhn",
                        "gender": "girl",
                        "age": 5,
                        "photoKey": "uploads/order-0042.png",
                    },
                    "dedication": {
                        "message": "May every season bring warm memories.",
                        "from": "Love, Casey",
                    },
                    "photo_path": str(sample_photo),
                }),
                encoding="utf-8",
            )

            order = load_order(storefront_json)
            self.assertEqual(order.film_id, "sample_holiday_short")
            self.assertEqual(order.tts_name, "JOR-duhn")
            self.assertEqual(order.gender, "girl")

            order_dir = orders_root / order.order_id
            crop_info = crop_child_photo(
                sample_photo,
                order_dir,
                order.order_id,
                retention_hours=24.0,
                storage_photo_key="uploads/order-0042.png",
            )
            crop_path = Path(crop_info["cropped_path"])
            self.assertTrue(crop_path.is_file())
            with Image.open(crop_path) as im:
                self.assertEqual(im.size, (600, 600))
                self.assertEqual(len(im.getexif()), 0)

            staged = order_dir / "intake" / "source_photo_staged.png"
            self.assertTrue(staged.is_file())

            # Before 24h: must NOT purge
            res_early = cleanup_expired_source_photos(orders_root, dry_run=False)
            self.assertEqual(len(res_early["purged"]), 0)
            self.assertTrue(staged.is_file())

            # After 25h: staged copy purged, original sample untouched, object-storage hook invoked
            deleted_keys: list[str] = []
            future = datetime.now(timezone.utc) + timedelta(hours=25)
            res_exp = cleanup_expired_source_photos(
                orders_root,
                dry_run=False,
                now_utc=future,
                storage_delete_hook=deleted_keys.append,
            )
            self.assertEqual(len(res_exp["purged"]), 1)
            self.assertFalse(staged.exists())
            self.assertTrue(sample_photo.is_file())
            self.assertEqual(deleted_keys, ["uploads/order-0042.png"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe required")
    def test_end_to_end_dryrun_mock_stitch_and_qa_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            films_dir = td_p / "films"
            _build_synthetic_film_package(films_dir)

            # Prepare synthetic upload + mock personalized video/audio assets ($0 spend)
            upload_png = td_p / "example_subject.png"
            _write_textured_png(upload_png, (600, 600), (175, 140, 120))

            mock_s02_png = td_p / "mock_s02_frame.png"
            _write_textured_png(mock_s02_png, (1280, 720), (70, 90, 115))
            mock_s02_mp4 = td_p / "mock_S02.mp4"
            _encode_synthetic_mp4(mock_s02_png, mock_s02_mp4, duration_sec=4.0)

            mock_s00_wav = td_p / "mock_S00.wav"
            mock_s02_wav = td_p / "mock_S02.wav"
            mock_s99_wav = td_p / "mock_S99.wav"
            _write_tone_wav(mock_s00_wav, duration_sec=1.8, freq_hz=300.0, amp=0.22)
            _write_tone_wav(mock_s02_wav, duration_sec=1.8, freq_hz=350.0, amp=0.22)
            _write_tone_wav(mock_s99_wav, duration_sec=2.4, freq_hz=280.0, amp=0.22)

            mock_manifest = td_p / "mock_assets.json"
            mock_manifest.write_text(
                json.dumps({
                    "videos": {"S02": str(mock_s02_mp4)},
                    "audio": {"S00": str(mock_s00_wav), "S02": str(mock_s02_wav), "S99": str(mock_s99_wav)},
                    "audio_already_tightened": True,
                }),
                encoding="utf-8",
            )

            order_json = td_p / "order.json"
            order_json.write_text(
                json.dumps({
                    "order_id": "ORDER-0001",
                    "film_id": "sample_holiday_short",
                    "child_name": "Alex",
                    "gender": "boy",
                    "photo_path": str(upload_png),
                    "dedication_body": "For Alex, stay curious and brave.",
                    "dedication_signature": "Love, Sam",
                }),
                encoding="utf-8",
            )

            out_dir = td_p / "out_order"
            summary = run_fulfillment(
                order_path=order_json,
                films_dir=films_dir,
                output_dir=out_dir,
                dry_run=True,
                mock_stitch=True,
                mock_assets_path=mock_manifest,
                max_clips=1,
                allow_reroll=False,
                workers=1,
                slot_filter=None,
                skip_video_api=False,
                skip_audio_api=False,
                video_provider="segmind",
            )

            self.assertEqual(summary["video"]["api_calls"], 0)
            self.assertEqual(summary["narration"]["api_calls"], 0)
            self.assertIsNotNone(summary["stitch"])
            self.assertTrue(Path(summary["stitch"]["delivery_mp4"]).is_file())
            self.assertIsNotNone(summary["qa"])
            self.assertEqual(len(summary["qa"]["defects"]), 0, f"Unexpected QA defects: {summary['qa']['defects']}")
            self.assertIn(summary["qa"]["overall_status"], ("PASS", "PASS_WITH_WARNINGS"))
            self.assertTrue(Path(summary["qa"]["qa_md"]).is_file())
            self.assertTrue(Path(summary["qa"]["frame_grid"]).is_file())


if __name__ == "__main__":
    unittest.main()
