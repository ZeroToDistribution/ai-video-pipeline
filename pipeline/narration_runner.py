"""ElevenLabs {name} narration generator + automatic neutral/he/she Evergreen stem selector."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .package_loader import FilmPackage, OrderSpec, PersonalizedLineSpec


def _ffmpeg() -> str:
    return shutil.which("ffmpeg") or "ffmpeg"


def _ffprobe() -> str:
    return shutil.which("ffprobe") or "ffprobe"


def probe_audio_duration(path: Path) -> float:
    out = subprocess.check_output(
        [_ffprobe(), "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        text=True,
    ).strip()
    return float(out)


def render_dedication_sentence(body: str, signature: str, child_name: str, strip_for_prefix: bool) -> str:
    """Format dedication body + signature cleanly without duplicate 'For <Name>,' prefixes."""
    clean_body = body.strip()
    if strip_for_prefix and child_name:
        pat = re.compile(rf"^\s*for\s+{re.escape(child_name)}\s*[,:\-–—]?\s*", re.IGNORECASE)
        clean_body = pat.sub("", clean_body).strip()
    sig = signature.strip()
    if clean_body and sig:
        if clean_body[-1] not in ".!?":
            clean_body += "."
        return f"{clean_body} {sig}"
    return clean_body or sig


def render_narration_text(line: PersonalizedLineSpec, order: OrderSpec) -> str:
    """Substitute {name}, gender pronouns, and dedication templates for TTS synthesis."""
    toks = order.gender_tokens()
    tmpl = line.text_template
    strip_for = "{dedication}" in tmpl and "for {name}" in tmpl.lower()

    # Format dedication body/signature using phonetic TTS overrides (on-screen cards keep original spelling)
    body_for_tts = order.dedication_body
    sig_for_tts = order.dedication_signature
    if order.pronunciation and order.child_name:
        body_for_tts = re.sub(
            rf"\b{re.escape(order.child_name)}\b",
            order.tts_name,
            body_for_tts,
            flags=re.IGNORECASE,
        )
    for src_word, phonetic in order.tts_replacements.items():
        body_for_tts = re.sub(rf"\b{re.escape(src_word)}\b", phonetic, body_for_tts, flags=re.IGNORECASE)
        sig_for_tts = re.sub(rf"\b{re.escape(src_word)}\b", phonetic, sig_for_tts, flags=re.IGNORECASE)
    ded_text = render_dedication_sentence(body_for_tts, sig_for_tts, order.tts_name, strip_for)

    text = tmpl
    replacements = {
        "{name}": order.tts_name,
        "{dedication}": ded_text,
        "{dedication_body}": body_for_tts.strip(),
        "{dedication_signature}": sig_for_tts.strip(),
        "{boy/girl}": toks["boy_girl"],
        "{boy_girl}": toks["boy_girl"],
        "{he/she}": toks["he_she"],
        "{he_she}": toks["he_she"],
        "{him/her}": toks["him_her"],
        "{him_her}": toks["him_her"],
        "{his/her}": toks["his_her"],
        "{his_her}": toks["his_her"],
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    text = re.sub(r"\s{2,}", " ", text).strip()

    unresolved = re.findall(r"\{[^}]+\}", text)
    if unresolved:
        raise ValueError(f"[{line.clip_id}] Unresolved narration placeholders: {unresolved}")
    return text


def tighten_wav(src: Path, dst: Path, tempo: float, max_sil: float) -> float:
    """Apply breath-tightening + highpass + gentle compression -> 48kHz stereo 24-bit WAV."""
    af = (
        f"silenceremove=start_periods=1:start_duration=0.04:start_threshold=-42dB:"
        f"stop_periods=-1:stop_duration={max_sil:.2f}:stop_threshold=-42dB,"
        f"areverse,silenceremove=start_periods=1:start_duration=0.04:start_threshold=-42dB,areverse,"
        f"atempo={tempo:.4f},"
        f"highpass=f=80,"
        f"acompressor=threshold=-22dB:ratio=2.0:attack=15:release=180:makeup=1.5dB,"
        f"aformat=sample_fmts=s32:sample_rates=48000:channel_layouts=stereo"
    )
    subprocess.run(
        [_ffmpeg(), "-y", "-v", "error", "-i", str(src), "-af", af, "-c:a", "pcm_s24le", str(dst)],
        check=True,
    )
    return probe_audio_duration(dst)


def mp3_bytes_to_48k_wav(mp3_bytes: bytes, wav_path: Path) -> float:
    """Decode ElevenLabs mp3_44100_128 bytes cleanly to 48kHz stereo 24-bit WAV."""
    tmp_mp3 = wav_path.with_suffix(".tmp.mp3")
    tmp_mp3.write_bytes(mp3_bytes)
    try:
        subprocess.run(
            [
                _ffmpeg(),
                "-y",
                "-v",
                "error",
                "-i",
                str(tmp_mp3),
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s24le",
                str(wav_path),
            ],
            check=True,
        )
    finally:
        if tmp_mp3.exists():
            tmp_mp3.unlink()
    return probe_audio_duration(wav_path)


BANNED_TTS_MODELS = {"eleven_multilingual_v2"}


def _voice_settings_for_model(model_id: str) -> dict[str, Any]:
    """Return expressive storybook voice settings for the selected ElevenLabs model."""
    if model_id == "eleven_v3":
        # eleven_v3 accepts discrete stability steps: 0.0 (Creative) / 0.5 (Natural) / 1.0 (Robust)
        return {
            "stability": 0.5,
            "similarity_boost": 0.78,
        }
    return {
        "stability": 0.40,
        "similarity_boost": 0.78,
        "style": 0.45,
        "use_speaker_boost": True,
    }


def _post_elevenlabs_tts(voice_id: str, model_id: str, text: str, api_key: str) -> tuple[bytes, str]:
    if model_id in BANNED_TTS_MODELS:
        raise ValueError(
            f"Refusing to call flat ElevenLabs model {model_id!r}; use 'eleven_v4' (with 'eleven_v3' fallback)."
        )
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128"
    payload = {
        "text": text,
        "model_id": model_id,
        "voice_settings": _voice_settings_for_model(model_id),
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            return resp.read(), model_id
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        # Graceful fallback to expressive eleven_v3 if eleven_v4 slug is unavailable on the account
        if err.code in (400, 422) and model_id != "eleven_v3" and ("model" in detail.lower() or "eleven_v4" in detail.lower()):
            return _post_elevenlabs_tts(voice_id, "eleven_v3", text, api_key)
        raise RuntimeError(f"ElevenLabs HTTP {err.code}: {detail[:400]}") from err


def resolve_all_narration_stems(
    pkg: FilmPackage,
    order: OrderSpec,
    order_dir: Path,
    dry_run: bool = True,
    allow_reroll: bool = False,
    mock_audio: dict[str, Path] | None = None,
    mock_already_tightened: bool = False,
) -> dict[str, Any]:
    """
    Generate (or mock/validate in dry-run) personalized {name} WAV stems and
    automatically select neutral + he/she Evergreen WAVs for every timeline clip.
    """
    aud_dir = order_dir / "personalized_audio"
    aud_dir.mkdir(parents=True, exist_ok=True)

    dedication_cids = {c.clip_id for c in pkg.clips if c.slot_type == "card" and c.card_kind == "dedication"}

    personalized_stems: dict[str, Path] = {}
    personalized_plan: list[dict[str, Any]] = []
    total_chars = 0
    api_calls = 0

    api_key = "" if dry_run else os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not dry_run and not api_key:
        raise RuntimeError("Missing ELEVENLABS_API_KEY in environment / .env for live TTS generation")

    voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "").strip() or pkg.tts_voice_id
    if not dry_run and (not voice_id or voice_id.startswith("YOUR_")):
        raise RuntimeError("Set ELEVENLABS_VOICE_ID in environment / .env or personalized_lines.json for live TTS")

    for cid, line in pkg.personalized_lines.items():
        text = render_narration_text(line, order)
        total_chars += len(text)
        raw_wav = aud_dir / f"{cid}_{order.slug}_raw.wav"
        final_wav = aud_dir / f"{cid}_{order.slug}_48k.wav"

        endpoint = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128"
        req_payload = {
            "text": text,
            "model_id": pkg.tts_model_id,
            "voice_settings": _voice_settings_for_model(pkg.tts_model_id),
        }

        dur_sec: float | None = None
        status = "dry_run_validated"
        model_used: str | None = pkg.tts_model_id
        needs_tighten = line.tempo > 1.005 or pkg.narration_tempo_default > 1.005

        if dry_run:
            if mock_audio and cid in mock_audio:
                src_wav = mock_audio[cid]
                if not src_wav.is_file():
                    raise FileNotFoundError(f"Missing mock personalized WAV for {cid}: {src_wav}")
                if needs_tighten and not mock_already_tightened:
                    dur_sec = tighten_wav(src_wav, final_wav, tempo=line.tempo, max_sil=line.max_silence_sec)
                else:
                    shutil.copy2(src_wav, final_wav)
                    dur_sec = probe_audio_duration(final_wav)
                personalized_stems[cid] = final_wav
                status = "mock_local_copied"
            elif final_wav.is_file():
                dur_sec = probe_audio_duration(final_wav)
                personalized_stems[cid] = final_wav
                status = "existing_cached"
        else:
            if final_wav.is_file() and not allow_reroll:
                dur_sec = probe_audio_duration(final_wav)
                personalized_stems[cid] = final_wav
                status = "skipped_existing_1roll_guard"
            else:
                if not raw_wav.is_file() or allow_reroll:
                    mp3_bytes, model_used = _post_elevenlabs_tts(voice_id, pkg.tts_model_id, text, api_key)
                    mp3_bytes_to_48k_wav(mp3_bytes, raw_wav)
                    api_calls += 1

                if needs_tighten:
                    dur_sec = tighten_wav(raw_wav, final_wav, tempo=line.tempo, max_sil=line.max_silence_sec)
                    if line.max_budget_sec and cid not in dedication_cids and dur_sec > line.max_budget_sec:
                        nudged_tempo = min(1.13, line.tempo * (dur_sec / line.max_budget_sec) * 1.01)
                        dur_sec = tighten_wav(raw_wav, final_wav, tempo=nudged_tempo, max_sil=line.max_silence_sec)
                else:
                    shutil.copy2(raw_wav, final_wav)
                    dur_sec = probe_audio_duration(final_wav)

                personalized_stems[cid] = final_wav
                status = "generated"

        personalized_plan.append({
            "clip_id": cid,
            "status": status,
            "model_used": model_used,
            "chars": len(text),
            "text": text,
            "endpoint": endpoint,
            "payload": req_payload,
            "wav_path": str(final_wav),
            "dur_sec": round(dur_sec, 3) if dur_sec is not None else None,
            "max_budget_sec": line.max_budget_sec,
        })

    # Resolve full clip-by-clip audio map across neutral, he/she pronoun swap, and personalized
    resolved_clip_audio: list[dict[str, Any]] = []
    counts = {"neutral": 0, "pronoun_he": 0, "pronoun_she": 0, "personalized": 0, "none": 0}
    for clip in pkg.clips:
        cid = clip.clip_id
        atype = clip.audio_slot_type
        stem_path: Path | None = None
        if atype == "neutral":
            stem_path = clip.audio_neutral_file
            counts["neutral"] += 1
        elif atype == "pronoun_swap":
            if order.gender == "boy":
                stem_path = clip.audio_he_file
                counts["pronoun_he"] += 1
            else:
                stem_path = clip.audio_she_file
                counts["pronoun_she"] += 1
        elif atype == "personalized":
            stem_path = personalized_stems.get(cid)
            counts["personalized"] += 1
        else:
            counts["none"] += 1

        if stem_path is not None and not stem_path.is_file():
            raise FileNotFoundError(f"Resolved narration stem missing for {cid}: {stem_path}")

        resolved_clip_audio.append({
            "clip_id": cid,
            "audio_slot_type": atype,
            "stem_path": str(stem_path) if stem_path else None,
            "dur_sec": round(probe_audio_duration(stem_path), 3) if stem_path else 0.0,
            "audio_offset_sec": clip.audio_offset_sec,
            "is_pre_tightened": (atype in ("neutral", "pronoun_swap")) or (pkg.narration_tempo_default > 1.005),
        })

    plan = {
        "mode": "dry_run" if dry_run else "live",
        "voice_id": voice_id,
        "voice_name": pkg.tts_voice_name,
        "model_id": pkg.tts_model_id,
        "gender": order.gender,
        "pronunciation_override": order.pronunciation,
        "total_personalized_chars": total_chars,
        "api_calls": api_calls,
        "stem_counts": counts,
        "personalized_lines": personalized_plan,
        "clip_audio_map": resolved_clip_audio,
    }
    plan_path = order_dir / "tts_dryrun_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan
