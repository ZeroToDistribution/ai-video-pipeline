# Shot/Reverse-Shot AI Video Pipeline (`~$4.00–$4.55` Blended COGS)

**Reference fulfillment architecture by [Zero to Distribution](#zero-to-distribution).**

A clean, manifest-driven Python + FFmpeg starter repository demonstrating how personalized 3-minute AI animated shorts achieve **photorealistic likeness at `~$4.00–$4.55` per new customized order** (marginal render cost)—compared to `$15–$100+` when generating a full 3-minute film from scratch once you factor in retries on higher-end models. *(Note: upfront base-scene production costs more depending on your video model and animation style; this architecture reuses those base scenes on every order.)*

> **Educational Starter Repository:** This repo contains the complete sanitized orchestration architecture, privacy hooks, broadcast FFmpeg stitcher, and automated QA gate—without proprietary film artwork, private story scripts, API credentials, or customer media. Everything runs cleanly out-of-the-box in `$0` dry-run mode.

---

## Why This Architecture Cuts Per-Order Render Costs

Generating an entire 3-minute film (30–35 shots) from scratch on every order can run anywhere from `$15` to over `$100` once you factor in 2–3× retries on higher-end video models, while multiplying physics/continuity failures and fulfillment latency.

Instead, production pipelines use classic cinema **Shot/Reverse-Shot editing** to separate each film into two layers:

1. **Evergreen Shots (~75%–80% of runtime, `$0.00` variable COGS):** Wide establishing shots, over-the-shoulder perspectives, environment physics, supporting characters, and action beats where the subject's face is never visible. Pre-rendered, color-graded to Rec.709 (`16–235` TV-legal), and stream-copied (`ffmpeg -c copy`) on every order.
2. **Personalized Close-Up Slots (6 × 4s = 24s total, `~$3.86` variable COGS):** Tight reaction and hero close-ups anchored by a **gray clay mannequin reference template** (`@Image2`, native `16:9` `>=1280w`). At fulfillment time, the pipeline sends `@Image1` (an EXIF-stripped `600×600` head-and-shoulders crop) + `@Image2` (the locked gray-mannequin frame) to a multi-reference image-to-video model (`Seedance 2.5 Flash`) with `generate_audio: false`. Because lighting, wardrobe, camera angle, and background are locked in `@Image2`, the model swaps only the likeness cleanly in one roll.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Order JSON +<br/>Source Photo"] --> B["1. photo_crop.py<br/>Face Detect + 600x600 Bust<br/>Strip EXIF + Purge Receipt"]
    B --> C["2. video_runner.py<br/>6 x 4s Reference-to-Video<br/>@Image1 Crop + @Image2 Mannequin"]
    A --> D["3. narration_runner.py<br/>ElevenLabs {name} & {dedication}<br/>+ Neutral / Pronoun Evergreen Stems"]
    A --> E["4. card_renderer.py<br/>Programmatic Rec.709 16-235<br/>Title & Closing Dedication Cards"]
    F["Pre-Graded Evergreen MP4s<br/>+ Reusable 48kHz M&E Bed"] --> G["5. stitcher.py<br/>-c copy Evergreen + xfade Dissolves<br/>Sidechain Duck + Two-Pass -14 LUFS"]
    C --> G
    D --> G
    E --> G
    G --> H["6. qa_gate.py<br/>0.5s / 2.0s / 3.5s Frame Grid<br/>Rec.709, 16-235 Luma, -14 LUFS Audit"]
    H --> I["Broadcast Delivery MP4<br/>+ qa_report.md"]
```

---

## Blended Unit Economics Breakdown (Per 3-Minute Personalized Film)

| Component | Volume per Order | Provider / Mechanism | Est. Variable Cost |
| :--- | :--- | :--- | ---: |
| **Evergreen Story Shots** | ~22–27 clips (`~2m 15s`) | Pre-graded `Rec.709` MP4s (`ffmpeg -c copy`) | `$0.00` |
| **Personalized Face Close-Ups** | 6 clips × 4s (`720p`, silent) | Seedance 2.5 Flash via Segmind (`~$0.643/clip`) | `$3.86` |
| **Personalized Narration Lines** | 6–10 `{name}` + dedication lines | ElevenLabs TTS (`~400–800` chars) | `$0.14–$0.29` |
| **Neutral & Pronoun Audio Stems** | ~20–24 pre-recorded WAVs | Pre-rendered `neutral` + `he`/`she` stems | `$0.00` |
| **Title & Dedication Cards** | 2 programmatic `bt709` MP4s | Pillow + FFmpeg local render | `$0.00` |
| **FFmpeg Stitch & QA Gate** | 1 broadcast master (`-14 LUFS`) | Local / worker CPU compute | `~$0.02–$0.05` |
| **Reroll Buffer (~5%–10% QA retry)** | Optional single-slot retry | Guarded by 1-roll cache + `--max-clips` | `$0.00–$0.35` |
| **Total Blended Variable COGS** | **Full ~3-minute 720p24 Master** | **End-to-End Automated** | **`$4.00–$4.55`** |

*Note: API pricing reflects published Segmind & ElevenLabs rates at the time of testing (December 2026) and may vary by tier or volume. Always run `--dry-run` before enabling live API spend.*

---

## Repository Structure

```text
shot-reverse-shot-ai-video-pipeline/
├── pipeline/
│   ├── __init__.py          # Package exports
│   ├── package_loader.py    # Manifest-driven film package & order loader
│   ├── photo_crop.py        # Multi-backend face cropper (600x600, EXIF strip, retention receipt)
│   ├── video_runner.py      # Segmind / Fal.ai / ModelArk reference-to-video runner + stop-loss guards
│   ├── modelark_runner.py   # Compatibility alias re-exporting video_runner
│   ├── narration_runner.py  # ElevenLabs TTS + neutral/pronoun stem router + phonetic overrides
│   ├── card_renderer.py     # TV-legal (16-235) Opening Title & Closing Dedication renderer
│   ├── stitcher.py          # FFmpeg Rec.709 (1-1-1) + two-pass -14 LUFS / -1.5 dBTP master stitcher
│   ├── qa_gate.py           # Automated frame extraction, edge-leak, luma & loudness QA gate
│   └── fulfill_order.py     # End-to-end CLI orchestrator
├── examples/
│   ├── sample_film_manifest.json   # Reference Evergreen vs. Personalized manifest schema
│   ├── sample_order.json           # Sanitized sample order JSON
│   └── sample_film_package/        # Example EDL, prompt slot, narration & card JSON configs
├── tests/
│   └── test_dryrun.py              # Self-contained $0 dry-run & synthetic FFmpeg stitch/QA test suite
├── .env.example
├── requirements.txt
└── LICENSE
```

---

## Quick Start (`$0` Dry-Run & Verification)

### 1. Prerequisites
- **Python 3.10+**
- **FFmpeg & FFprobe** on `PATH` (e.g., `brew install ffmpeg` on macOS or `sudo apt install ffmpeg` on Ubuntu/Debian)

### 2. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the Self-Contained `$0` Dry-Run Test Suite
This verifies every module—manifest parsing, EXIF-stripped `600×600` photo cropping, retention-window purge hooks, multi-provider redacted payload generation, pronoun/phonetic narration routing, Rec.709 card encoding, and a full synthetic FFmpeg stitch + automated QA audit—with **zero API calls and zero spend**:

```bash
python3 -m unittest discover -s tests -v
```

### 4. Inspect CLI Dry-Run & Guardrail Flags
```bash
# Validate a real film package + order at $0 (writes redacted payload & TTS plans)
python3 -m pipeline.fulfill_order \
  --order examples/sample_order.json \
  --films-dir ./films \
  --dry-run

# Single-slot live parity test (hard-capped at 1 clip, skips audio API)
cp .env.example .env  # add your own API keys first
python3 -m pipeline.fulfill_order \
  --order examples/sample_order.json \
  --films-dir ./films \
  --slot S02 \
  --max-clips 1 \
  --skip-audio-api

# Run the expired intake photo purge sweeper (dry-run preview first)
python3 -m pipeline.fulfill_order --cleanup-expired --dry-run
```

### Built-In Spend & Quality Guardrails
- **1-Roll-Max Cache Guard:** Existing generated clips and WAV stems are automatically reused unless `--allow-reroll` is explicitly passed.
- **Hard Stop-Loss (`--max-clips`):** Caps maximum video API submissions per invocation.
- **Pre-Flight Prompt & Dimension Validator:** Rejects unresolved `{tokens}`, stylization regressions, non-`600×600` subject crops, or non-`16:9` templates **before** any API call fires.
- **Defects-First Automated QA (`qa_gate.py`):** Extracts full-resolution `1280×720` PNGs at `0.5s`, `2.0s`, and `3.5s` for every personalized clip, compiles a contact sheet (`qa_personalized_grid.png`), checks sharpness, edge-leaks, background drift, `bt709`/`tv` color tags, `16–235` luma bounds, and `-14.0 LUFS / -1.5 dBTP` loudness, and exits non-zero on critical defects.

---

## Privacy-by-Design Notes (Handling Children's Photos Safely)

When building personalized family or children's media workflows (COPPA / PIPEDA / GDPR-K), privacy architecture should be enforced in code rather than left to manual cleanup:

1. **Client-Side / On-Device EXIF Stripping:** Strip GPS coordinates, camera serial numbers, and EXIF metadata before or immediately upon upload; `photo_crop.py` also re-encodes fresh PNG bytes with zero EXIF/ICC/GPS metadata.
2. **Scoped Intake Fence + Automated Purge (`retention_hours`, default `24h`):** Every order writes a timestamped `coppa_cleanup_receipt.json`. Running `cleanup_expired_source_photos()` deletes expired raw source photos strictly inside `<order_dir>/intake/` and triggers an optional object-storage delete hook (`storage_delete_hook`) without ever touching deliverables or template assets.
3. **7-Day Delivery Auto-Delete Lifecycle:** In production object storage (e.g., S3-compatible buckets), configure an automated **7-day object lifecycle rule** on rendered delivery MP4s and temporary signed URLs so customer videos are not retained indefinitely.
4. **Zero-Retention API Headers:** When using `--video-provider fal`, the runner automatically attaches `X-Fal-Store-IO: 0` and a 1-hour object lifecycle preference header.

---

## Tooling & Documentation Links (Transparent FTC Note)

*Disclosure: This repository itself contains standard documentation links with no referral tracking. In the companion **Zero to Distribution** YouTube breakdown, links marked `(affiliate)` earn a commission at no extra cost to you. Every API integrated here is one we actually paid for and benchmarked in production.*

- **Segmind API Docs (Seedance 2.5 Flash):** https://www.segmind.com/models
- **ElevenLabs API Docs (Text-to-Speech):** https://elevenlabs.io/docs/api-reference/text-to-speech
- **Fal.ai Queue API Docs:** https://fal.ai/docs
- **FFmpeg Documentation:** https://ffmpeg.org/documentation.html

---

## Zero to Distribution

Built and open-sourced as the companion starter codebase for our breakdown of the personalized AI movie market, unit economics, and Meta ad-auction dynamics.

- **Watch the Full Breakdown:** https://youtu.be/P79UQ10FmrU

Released under the [MIT License](LICENSE).
