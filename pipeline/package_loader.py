"""Unified film package & customer order loader driven by film_manifest.json."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent

STORY_SLUG_TO_FILM_ID = {
    "holiday": "sample_holiday_short",
    "sample": "sample_holiday_short",
    "episode1": "example_episode",
    "example": "example_episode",
}

DEFAULT_AI_POLISH_VF = "eq=contrast=1.02:saturation=1.03:gamma=1.01,unsharp=3:3:0.25:3:3:0.0"


@dataclass
class OrderSpec:
    """Normalized order payload for automated Shot/Reverse-Shot fulfillment."""

    order_id: str
    film_id: str
    child_name: str
    gender: str  # "boy" | "girl"
    photo_path: Path
    dedication_body: str
    dedication_signature: str
    pronunciation: str | None = None
    tts_replacements: dict[str, str] = field(default_factory=dict)
    retention_hours: float = 24.0
    delete_source_after_crop: bool = False
    raw_order: dict[str, Any] = field(default_factory=dict)

    @property
    def tts_name(self) -> str:
        """Return phonetic pronunciation for TTS when supplied, else child_name."""
        return (self.pronunciation or "").strip() or self.child_name

    @property
    def slug(self) -> str:
        safe = re.sub(r"[^a-z0-9]+", "_", self.child_name.strip().lower()).strip("_")
        return safe or "subject"

    def gender_tokens(self) -> dict[str, str]:
        """Return pronoun & noun substitution map for boy/girl."""
        if self.gender == "boy":
            return {
                "boy_girl": "boy",
                "he_she": "he",
                "him_her": "him",
                "his_her": "his",
                "himself_herself": "himself",
            }
        return {
            "boy_girl": "girl",
            "he_she": "she",
            "him_her": "her",
            "his_her": "her",
            "himself_herself": "herself",
        }


@dataclass
class NormalizedClip:
    """Unified EDL clip record across Evergreen, Personalized, and Card slots."""

    seq: int
    clip_id: str
    act: str
    slot_type: str  # "evergreen" | "personalized" | "card"
    in_sec: float
    out_sec: float
    speed: float
    vf_override: str
    grade_vf: str
    dissolve_in_sec: float
    fade_in_sec: float
    fade_out_sec: float
    optical_flow: bool
    card_kind: str
    expected_dur_sec: float | None
    evergreen_file: Path | None
    template_file: Path | None
    audio_slot_type: str  # "neutral" | "pronoun_swap" | "personalized" | "none"
    audio_offset_sec: float
    audio_tempo: float
    max_silence_sec: float
    audio_neutral_file: Path | None
    audio_he_file: Path | None
    audio_she_file: Path | None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class PromptSlot:
    """Normalized personalized multi-reference video slot definition."""

    clip_id: str
    template_file: Path
    model: str
    duration_sec: int
    resolution: str
    ratio: str
    generate_audio: bool
    prompt_template: str


@dataclass
class PersonalizedLineSpec:
    """Normalized ElevenLabs personalized voice line definition."""

    clip_id: str
    text_template: str
    audio_offset_sec: float
    tempo: float
    max_silence_sec: float
    max_budget_sec: float | None
    notes: str = ""


@dataclass
class FilmPackage:
    """Complete verified film package rooted at <films_dir>/<film_id>/."""

    film_id: str
    title: str
    pkg_dir: Path
    manifest: dict[str, Any]
    edl: dict[str, Any]
    fps: int
    width: int
    height: int
    expected_total_frames: int
    expected_runtime_sec: float
    min_runtime_sec: float
    me_bed_path: Path
    target_lufs: float
    wav_true_peak_ceiling_dbtp: float
    post_aac_max_dbtp: float
    narration_tempo_default: float
    trim_internal_silence_default: float
    min_voice_gap_sec: float
    clips: list[NormalizedClip]
    prompt_slots: dict[str, PromptSlot]
    tts_model_id: str
    tts_voice_id: str
    tts_voice_name: str
    personalized_lines: dict[str, PersonalizedLineSpec]
    card_spec: dict[str, Any]


def load_dotenv(env_path: Path | None = None) -> None:
    """Populate os.environ from .env without overriding existing environment vars."""
    target = env_path or (ROOT_DIR / ".env")
    if not target.is_file():
        return
    for line in target.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_order(order_path: Path, base_dir: Path | None = None) -> OrderSpec:
    """Load either a flat pipeline order JSON or a nested storefront Order JSON."""
    raw = json.loads(order_path.read_text(encoding="utf-8"))
    anchor = base_dir or ROOT_DIR

    # Support nested storefront Order shape (subject/child + dedication + story)
    if "child" in raw and isinstance(raw["child"], dict):
        child = raw["child"]
        ded = raw.get("dedication", {})
        story_slug = str(raw.get("story") or raw.get("adventure") or "").strip().lower()
        film_id = raw.get("film_id") or STORY_SLUG_TO_FILM_ID.get(story_slug, "")
        child_name = str(child.get("name", "")).strip()
        gender = str(child.get("gender", "")).strip().lower()
        photo_raw = raw.get("photo_path") or child.get("photoPath") or child.get("photoKey") or ""
        dedication_body = str(raw.get("dedication_body") or ded.get("message") or "").strip()
        dedication_signature = str(raw.get("dedication_signature") or ded.get("from") or "").strip()
        pronunciation = child.get("pronunciation")
        order_id = str(raw.get("order_id") or raw.get("id") or f"ORDER-{film_id}-{child_name.lower()}")
    else:
        film_id = str(raw.get("film_id", "")).strip()
        child_name = str(raw.get("child_name", "")).strip()
        gender = str(raw.get("gender", "")).strip().lower()
        photo_raw = str(raw.get("photo_path", "")).strip()
        dedication_body = str(raw.get("dedication_body", "")).strip()
        dedication_signature = str(raw.get("dedication_signature", "")).strip()
        pronunciation = raw.get("pronunciation")
        order_id = str(raw.get("order_id") or "").strip()

    if not film_id:
        raise ValueError(f"Order JSON missing film_id: {order_path}")
    if not child_name:
        raise ValueError(f"Order JSON missing child_name: {order_path}")
    if gender not in ("boy", "girl"):
        raise ValueError(f"Order JSON gender must be 'boy' or 'girl', got: {gender!r}")
    if not photo_raw:
        raise ValueError(f"Order JSON missing photo_path: {order_path}")

    p = Path(photo_raw)
    if not p.is_absolute():
        p_from_order = (order_path.parent / p).resolve()
        p_from_root = (anchor / p).resolve()
        photo_path = p_from_order if p_from_order.exists() else p_from_root
    else:
        photo_path = p

    if not order_id:
        safe_name = re.sub(r"[^a-z0-9]+", "_", child_name.lower()).strip("_") or "subject"
        order_id = f"{film_id}_{safe_name}"

    raw_tts_rep = raw.get("tts_replacements")
    tts_replacements: dict[str, str] = {}
    if isinstance(raw_tts_rep, dict):
        tts_replacements = {
            str(k).strip(): str(v).strip()
            for k, v in raw_tts_rep.items()
            if str(k).strip() and str(v).strip()
        }

    return OrderSpec(
        order_id=order_id,
        film_id=film_id,
        child_name=child_name,
        gender=gender,
        photo_path=photo_path,
        dedication_body=dedication_body,
        dedication_signature=dedication_signature,
        pronunciation=str(pronunciation).strip() if pronunciation else None,
        tts_replacements=tts_replacements,
        retention_hours=float(raw.get("retention_hours", 24.0)),
        delete_source_after_crop=bool(raw.get("delete_source_after_crop", False)),
        raw_order=raw,
    )


def _normalize_video_model(raw_model: str | None) -> str:
    m = (raw_model or "").strip()
    if not m or m == "seedance-2.5-flash":
        return "dreamina-seedance-2-5-flash-261115"
    return m


def _find_evergreen_file(pkg_dir: Path, idx: int, clip_id: str, raw_clip: dict[str, Any]) -> Path:
    pkg_rel = raw_clip.get("package_file")
    if pkg_rel:
        cand = pkg_dir / pkg_rel
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"Missing declared evergreen package_file for {clip_id}: {cand}")
    cand = pkg_dir / "evergreen_pregraded" / f"{idx:02d}_{clip_id}_evergreen.mp4"
    if cand.is_file():
        return cand
    matches = sorted((pkg_dir / "evergreen_pregraded").glob(f"*_{clip_id}_evergreen.mp4"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Missing pregraded evergreen clip for {clip_id} in {pkg_dir / 'evergreen_pregraded'}")


def _find_template_file(
    pkg_dir: Path,
    clip_id: str,
    raw_clip: dict[str, Any],
    prompt_slots: dict[str, PromptSlot],
) -> Path:
    if clip_id in prompt_slots and prompt_slots[clip_id].template_file.is_file():
        return prompt_slots[clip_id].template_file
    rel = raw_clip.get("package_template")
    if rel:
        p = pkg_dir / rel
        if p.is_file():
            return p
    matches = sorted((pkg_dir / "templates").glob(f"tpl_{clip_id}*.png"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Missing mannequin template for personalized clip {clip_id} in {pkg_dir / 'templates'}")


def load_film_package(film_id: str, films_dir: Path | None = None) -> FilmPackage:
    """Load and validate a packaged film directory strictly from film_manifest.json."""
    base_films = films_dir or (ROOT_DIR / "films")
    pkg_dir = base_films / film_id
    manifest_path = pkg_dir / "film_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing film_manifest.json: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("film_id") != film_id:
        raise ValueError(f"Manifest film_id {manifest.get('film_id')!r} != requested {film_id!r}")

    edl_path = pkg_dir / "edl.json"
    prompts_path = pkg_dir / "templates" / "prompts.json"
    lines_path = pkg_dir / "audio" / "personalized_lines.json"
    card_spec_path = pkg_dir / "cards" / "card_spec.json"
    for req in (edl_path, prompts_path, lines_path, card_spec_path):
        if not req.is_file():
            raise FileNotFoundError(f"Incomplete film package {film_id}: missing {req}")

    edl = json.loads(edl_path.read_text(encoding="utf-8"))
    prompts_cfg = json.loads(prompts_path.read_text(encoding="utf-8"))
    lines_cfg = json.loads(lines_path.read_text(encoding="utf-8"))
    card_spec = json.loads(card_spec_path.read_text(encoding="utf-8"))

    # Parse personalized video prompt slots (dict or list)
    prompt_slots: dict[str, PromptSlot] = {}
    raw_slots = prompts_cfg.get("slots", {})
    slot_items = raw_slots.values() if isinstance(raw_slots, dict) else raw_slots
    for item in slot_items:
        cid = item.get("clip_id") or item.get("shot_id")
        if not cid:
            raise ValueError(f"Prompt slot missing clip_id/shot_id in {prompts_path}")
        tpl_path = pkg_dir / item["template_file"]
        if not tpl_path.is_file():
            raise FileNotFoundError(f"Missing template image for {cid}: {tpl_path}")
        prompt_slots[cid] = PromptSlot(
            clip_id=cid,
            template_file=tpl_path,
            model=_normalize_video_model(item.get("model")),
            duration_sec=int(item.get("duration_sec") or item.get("duration") or 4),
            resolution=str(item.get("resolution") or "720p"),
            ratio=str(item.get("aspect_ratio") or item.get("ratio") or "16:9"),
            generate_audio=bool(item.get("generate_audio", False)),
            prompt_template=str(item.get("prompt_template") or item.get("prompt") or ""),
        )

    # Parse personalized narration lines (dict or list)
    pers_lines: dict[str, PersonalizedLineSpec] = {}
    raw_lines = lines_cfg.get("lines", {})
    line_items = raw_lines.values() if isinstance(raw_lines, dict) else raw_lines
    for item in line_items:
        cid = item.get("clip_id") or item.get("shot_id")
        if not cid:
            raise ValueError(f"Personalized line missing clip_id/shot_id in {lines_path}")
        pers_lines[cid] = PersonalizedLineSpec(
            clip_id=cid,
            text_template=str(item.get("text_template") or item.get("template") or ""),
            audio_offset_sec=float(item.get("audio_offset_sec", 0.30)),
            tempo=float(item.get("tempo", 1.0)),
            max_silence_sec=float(item.get("max_silence_sec", 0.45)),
            max_budget_sec=float(item["max_budget_sec"]) if item.get("max_budget_sec") is not None else None,
            notes=str(item.get("notes", "")),
        )

    # Timeline & audio bus settings
    tspec = edl.get("timeline_spec", {})
    abus = edl.get("audio_bus", {})
    me_rel = abus.get("m_and_e_bed", "audio/bus_M_and_E_48k.wav")
    me_bed_path = pkg_dir / me_rel
    if not me_bed_path.is_file():
        raise FileNotFoundError(f"Missing M&E bed: {me_bed_path}")

    res = manifest["resolution"]
    fps = int(manifest.get("fps") or edl.get("fps") or tspec.get("fps") or 24)
    width = int(res["width"])
    height = int(res["height"])

    raw_clips = edl["clips"]
    default_grade_vf = str(tspec.get("default_grade_vf", DEFAULT_AI_POLISH_VF))

    normalized_clips: list[NormalizedClip] = []
    for idx, c in enumerate(raw_clips):
        cid = c.get("clip_id") or c.get("id")
        if not cid:
            raise ValueError(f"EDL clip #{idx} missing clip_id/id")
        raw_slot = str(c.get("slot_type", "")).strip()
        if raw_slot in ("programmatic_card", "card"):
            slot_type = "card"
        elif raw_slot in ("evergreen", "legacy_reuse"):
            slot_type = "evergreen"
        elif raw_slot == "personalized":
            slot_type = "personalized"
        else:
            raise ValueError(f"Unsupported slot_type {raw_slot!r} on clip {cid}")

        in_sec = float(c.get("in_sec", 0.0))
        out_sec = float(c.get("out_sec", 4.0))
        speed = float(c.get("video_speed") if "video_speed" in c else c.get("speed", 1.0))
        dissolve_in = float(c.get("dissolve_in_sec", 0.0))

        fade_in = float(c.get("fade_in_sec", 0.60 if slot_type == "card" else 0.0))
        fade_out = float(c.get("fade_out_sec", 0.60 if slot_type == "card" else 0.0))

        vf_override = str(c.get("vf_override") or c.get("vf_extra") or "")
        if "grade_vf" in c:
            grade_vf = str(c.get("grade_vf") or "")
        elif slot_type == "personalized":
            grade_vf = default_grade_vf
        else:
            grade_vf = ""

        card_kind = str(
            c.get("card_kind")
            or ("title" if idx == 0 and slot_type == "card" else ("dedication" if slot_type == "card" else ""))
        )
        ev_file = _find_evergreen_file(pkg_dir, idx, cid, c) if slot_type == "evergreen" else None
        tpl_file = _find_template_file(pkg_dir, cid, c, prompt_slots) if slot_type == "personalized" else None

        # Audio slot normalization
        explicit_atype = c.get("audio_slot_type")
        neu_file: Path | None = None
        he_file: Path | None = None
        she_file: Path | None = None

        if explicit_atype:
            audio_slot_type = str(explicit_atype)
            if audio_slot_type == "neutral" and c.get("audio_neutral_file"):
                neu_file = pkg_dir / c["audio_neutral_file"]
            elif audio_slot_type == "pronoun_swap":
                he_file = (pkg_dir / c["audio_he_file"]) if c.get("audio_he_file") else None
                she_file = (pkg_dir / c["audio_she_file"]) if c.get("audio_she_file") else None
        else:
            if cid in pers_lines:
                audio_slot_type = "personalized"
            else:
                he_cand = pkg_dir / "audio" / "narration_he" / f"{cid}_he.wav"
                she_cand = pkg_dir / "audio" / "narration_she" / f"{cid}_she.wav"
                neu_cand = pkg_dir / "audio" / "narration_neutral" / f"{cid}_evergreen.wav"
                if not neu_cand.is_file() and (pkg_dir / "audio" / "narration_neutral").is_dir():
                    matches = sorted((pkg_dir / "audio" / "narration_neutral").glob(f"{cid}_*.wav"))
                    if matches:
                        neu_cand = matches[0]
                if he_cand.is_file() and she_cand.is_file():
                    audio_slot_type = "pronoun_swap"
                    he_file, she_file = he_cand, she_cand
                elif neu_cand.is_file():
                    audio_slot_type = "neutral"
                    neu_file = neu_cand
                else:
                    audio_slot_type = "none"

        if audio_slot_type == "neutral" and (neu_file is None or not neu_file.is_file()):
            raise FileNotFoundError(f"Missing neutral narration stem for {cid}: {neu_file}")
        if audio_slot_type == "pronoun_swap" and (
            not he_file or not he_file.is_file() or not she_file or not she_file.is_file()
        ):
            raise FileNotFoundError(f"Missing pronoun narration stems for {cid}: {he_file}, {she_file}")

        if cid in pers_lines:
            a_off = float(c.get("audio_offset_sec", pers_lines[cid].audio_offset_sec))
        else:
            default_off = 0.60 if card_kind == "title" else 0.30
            a_off = float(c.get("audio_offset_sec", default_off))

        normalized_clips.append(
            NormalizedClip(
                seq=int(c.get("seq", idx)),
                clip_id=cid,
                act=str(c.get("act", "")),
                slot_type=slot_type,
                in_sec=in_sec,
                out_sec=out_sec,
                speed=speed,
                vf_override=vf_override,
                grade_vf=grade_vf,
                dissolve_in_sec=dissolve_in,
                fade_in_sec=fade_in,
                fade_out_sec=fade_out,
                optical_flow=bool(c.get("optical_flow", False)),
                card_kind=card_kind,
                expected_dur_sec=float(c["expected_dur_sec"]) if c.get("expected_dur_sec") is not None else None,
                evergreen_file=ev_file,
                template_file=tpl_file,
                audio_slot_type=audio_slot_type,
                audio_offset_sec=a_off,
                audio_tempo=float(c.get("audio_tempo", tspec.get("narration_tempo", 1.0))),
                max_silence_sec=float(c.get("max_silence_sec", tspec.get("trim_internal_silence_sec", 0.45))),
                audio_neutral_file=neu_file,
                audio_he_file=he_file,
                audio_she_file=she_file,
                raw=c,
            )
        )

    # Validate manifest counts strictly
    counts = manifest.get("counts", {})
    he_dir = pkg_dir / "audio" / "narration_he"
    she_dir = pkg_dir / "audio" / "narration_she"
    actual_counts = {
        "total_clips": len(normalized_clips),
        "evergreen_pregraded": sum(1 for c in normalized_clips if c.slot_type == "evergreen"),
        "personalized_video": sum(1 for c in normalized_clips if c.slot_type == "personalized"),
        "programmatic_cards": sum(1 for c in normalized_clips if c.slot_type == "card"),
        "audio_neutral": sum(1 for c in normalized_clips if c.audio_slot_type == "neutral"),
        "audio_pronoun_he": len(list(he_dir.glob("*.wav"))) if he_dir.is_dir() else 0,
        "audio_pronoun_she": len(list(she_dir.glob("*.wav"))) if she_dir.is_dir() else 0,
        "audio_personalized": len(pers_lines),
    }
    for k, expected_val in counts.items():
        if k in actual_counts and actual_counts[k] != int(expected_val):
            raise ValueError(
                f"Manifest count mismatch for {film_id}.{k}: manifest={expected_val} vs actual={actual_counts[k]}"
            )

    tts_model_id = str(lines_cfg.get("model_id", "eleven_v4")).strip()
    if tts_model_id == "eleven_multilingual_v2":
        raise ValueError(
            f"Film package {film_id} declares flat TTS model 'eleven_multilingual_v2' in {lines_path}; "
            "use 'eleven_v4' (with automatic 'eleven_v3' fallback) for expressive narration."
        )

    default_voice_id = os.environ.get("ELEVENLABS_VOICE_ID") or "YOUR_ELEVENLABS_VOICE_ID"
    return FilmPackage(
        film_id=film_id,
        title=str(manifest.get("title") or edl.get("title") or film_id),
        pkg_dir=pkg_dir,
        manifest=manifest,
        edl=edl,
        fps=fps,
        width=width,
        height=height,
        expected_total_frames=int(manifest.get("expected_total_frames", 0)),
        expected_runtime_sec=float(manifest.get("expected_runtime_sec", 165.0)),
        min_runtime_sec=float(tspec.get("min_runtime_sec", 10.0)),
        me_bed_path=me_bed_path,
        target_lufs=float(abus.get("target_lufs", -14.0)),
        wav_true_peak_ceiling_dbtp=float(abus.get("wav_true_peak_ceiling_dbtp", -2.0)),
        post_aac_max_dbtp=float(abus.get("post_aac_max_dbtp", -1.5)),
        narration_tempo_default=float(tspec.get("narration_tempo", 1.0)),
        trim_internal_silence_default=float(tspec.get("trim_internal_silence_sec", 0.45)),
        min_voice_gap_sec=float(tspec.get("min_voice_gap_sec", 0.25)),
        clips=normalized_clips,
        prompt_slots=prompt_slots,
        tts_model_id=tts_model_id,
        tts_voice_id=str(lines_cfg.get("voice_id") or default_voice_id),
        tts_voice_name=str(lines_cfg.get("voice_name") or "Storybook Narrator"),
        personalized_lines=pers_lines,
        card_spec=card_spec,
    )
