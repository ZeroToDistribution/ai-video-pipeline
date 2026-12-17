"""Multi-provider Seedance 2.5 Flash reference-to-video runner (Segmind, Fal.ai, BytePlus ModelArk)."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image

from .package_loader import FilmPackage, OrderSpec, PromptSlot


DEFAULT_ARK_BASE_URL = "https://ark.ap-southeast.bytepluses.com/api/v3"
DEFAULT_FLASH_MODEL = "dreamina-seedance-2-5-flash-261115"
DEFAULT_FAL_ENDPOINT = "bytedance/seedance-2.5/flash/reference-to-video"
DEFAULT_FAL_QUEUE_BASE = "https://queue.fal.run"
DEFAULT_SEGMIND_URL = "https://api.segmind.com/v1/seedance-2.5-flash"
DEFAULT_SEGMIND_UPLOAD_URL = "https://workflows-api.segmind.com/upload-asset"

# Prompt guardrails preventing stylization regressions that break photorealistic likeness
SAFE_ZERO_CLAUSE_RE = re.compile(r"\(\s*zero\s+3d\s+or\s+cartoon\s+stylization[^)]*\)", re.IGNORECASE)
BANNED_PROMPT_PATTERNS = [
    re.compile(r"\bpixar\b", re.IGNORECASE),
    re.compile(r"\bcartoon\b", re.IGNORECASE),
    re.compile(r"\b3d\s+animation\b", re.IGNORECASE),
    re.compile(r"\bnarrow\s+head\s+shape\b", re.IGNORECASE),
]


def render_personalized_prompt(template: str, order: OrderSpec) -> str:
    """Substitute gender tokens across {boy/girl} and {boy_girl} prompt schemas."""
    toks = order.gender_tokens()
    replacements = {
        "{boy/girl}": toks["boy_girl"],
        "{boy_girl}": toks["boy_girl"],
        "{he/she}": toks["he_she"],
        "{he_she}": toks["he_she"],
        "{him/her}": toks["him_her"],
        "{him_her}": toks["him_her"],
        "{his/her}": toks["his_her"],
        "{his_her}": toks["his_her"],
        "{himself/herself}": toks["himself_herself"],
        "{himself_herself}": toks["himself_herself"],
    }
    text = template
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text


def validate_prompt_and_refs(slot: PromptSlot, rendered_prompt: str, child_crop_path: Path) -> None:
    """Enforce prompt guardrails and reference image dimension constraints before any API spend."""
    unresolved = re.findall(r"\{[^}]+\}", rendered_prompt)
    if unresolved:
        raise ValueError(f"[{slot.clip_id}] Unresolved prompt placeholders: {unresolved}")
    if "@Image1" not in rendered_prompt or "@Image2" not in rendered_prompt:
        raise ValueError(f"[{slot.clip_id}] Prompt must reference both @Image1 and @Image2")
    scrubbed_prompt = SAFE_ZERO_CLAUSE_RE.sub("", rendered_prompt)
    for pat in BANNED_PROMPT_PATTERNS:
        if pat.search(scrubbed_prompt):
            raise ValueError(f"[{slot.clip_id}] Banned prompt regression matched {pat.pattern!r}")

    with Image.open(child_crop_path) as cim:
        if cim.size != (600, 600):
            raise ValueError(f"[{slot.clip_id}] @Image1 must be 600x600 crop, got {cim.size}")

    with Image.open(slot.template_file) as tim:
        tw, th = tim.size
        ratio = tw / float(th)
        if tw < 1280 or abs(ratio - (16.0 / 9.0)) / (16.0 / 9.0) > 0.005:
            raise ValueError(f"[{slot.clip_id}] @Image2 template must be native 16:9 >=1280w, got {tim.size}")


def ffprobe_video(path: Path) -> dict[str, Any]:
    """Probe generated clip resolution, fps, duration, and confirm audio=NONE."""
    ffprobe_bin = shutil.which("ffprobe") or "ffprobe"
    out = subprocess.check_output(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate:format=duration",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    data = json.loads(out)
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    return {
        "width": int(v.get("width", 0)),
        "height": int(v.get("height", 0)),
        "fps": v.get("r_frame_rate"),
        "duration": round(float(data.get("format", {}).get("duration", 0.0)), 3),
        "audio": "PRESENT" if has_audio else "NONE",
    }


def _to_data_uri(img_path: Path) -> str:
    ext = img_path.suffix.lower().lstrip(".") or "png"
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_modelark_payload(
    slot: PromptSlot,
    rendered_prompt: str,
    child_crop_path: Path,
    model_id: str,
    redact_images: bool = False,
) -> dict[str, Any]:
    """Construct BytePlus ModelArk multi-reference payload (@Image1 subject + @Image2 mannequin template)."""
    if redact_images:
        img1_url = f"data:image/png;base64,<REDACTED:{child_crop_path.stat().st_size}B>"
        img2_url = f"data:image/png;base64,<REDACTED:{slot.template_file.stat().st_size}B>"
    else:
        img1_url = _to_data_uri(child_crop_path)
        img2_url = _to_data_uri(slot.template_file)

    return {
        "model": model_id,
        "content": [
            {"type": "text", "text": rendered_prompt},
            {"type": "image_url", "image_url": {"url": img1_url}, "role": "reference_image"},
            {"type": "image_url", "image_url": {"url": img2_url}, "role": "reference_image"},
        ],
        "ratio": slot.ratio,
        "resolution": slot.resolution,
        "duration": int(slot.duration_sec),
        "generate_audio": False,
        "watermark": False,
    }


def build_fal_payload(
    slot: PromptSlot,
    rendered_prompt: str,
    child_crop_path: Path,
    redact_images: bool = False,
) -> dict[str, Any]:
    """Construct Fal.ai Seedance 2.5 Flash reference-to-video payload (@Image1 subject + @Image2 template)."""
    if redact_images:
        img1_url = f"data:image/png;base64,<REDACTED:{child_crop_path.stat().st_size}B>"
        img2_url = f"data:image/png;base64,<REDACTED:{slot.template_file.stat().st_size}B>"
    else:
        img1_url = _to_data_uri(child_crop_path)
        img2_url = _to_data_uri(slot.template_file)

    return {
        "prompt": rendered_prompt,
        "task": "reference",
        "image_urls": [img1_url, img2_url],
        "aspect_ratio": slot.ratio,
        "resolution": slot.resolution,
        "duration": int(slot.duration_sec),
        "generate_audio": False,
    }


def build_segmind_payload(
    slot: PromptSlot,
    rendered_prompt: str,
    child_crop_path: Path,
    redact_images: bool = False,
) -> dict[str, Any]:
    """Construct Segmind REST API Seedance 2.5 Flash reference payload (@Image1 subject + @Image2 template)."""
    if redact_images:
        img1_url = f"data:image/png;base64,<REDACTED:{child_crop_path.stat().st_size}B>"
        img2_url = f"data:image/png;base64,<REDACTED:{slot.template_file.stat().st_size}B>"
    else:
        img1_url = _to_data_uri(child_crop_path)
        img2_url = _to_data_uri(slot.template_file)

    return {
        "prompt": rendered_prompt,
        "reference_images": [img1_url, img2_url],
        "duration": int(slot.duration_sec),
        "resolution": slot.resolution,
        "aspect_ratio": slot.ratio,
        "generate_audio": False,
    }


def _segmind_upload_assets(data_uris: list[str], api_key: str) -> list[str]:
    """Upload base64 data URIs to Segmind asset storage to obtain HTTPS URLs required by v1/seedance-2.5-flash."""
    req = urllib.request.Request(
        DEFAULT_SEGMIND_UPLOAD_URL,
        data=json.dumps({"data_urls": data_uris}).encode("utf-8"),
        headers={
            "accept": "application/json, text/plain, */*",
            "x-api-key": api_key,
            "content-type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Segmind upload-asset HTTP {err.code} {err.reason}: {detail}") from err

    urls = res.get("file_urls") or res.get("urls") or res.get("data")
    if not isinstance(urls, list) or len(urls) != len(data_uris):
        raise RuntimeError(f"Unexpected Segmind upload-asset response: {res}")
    return [str(u) for u in urls]


def _submit_and_poll_segmind(
    slot: PromptSlot,
    payload: dict[str, Any],
    out_mp4: Path,
    endpoint_url: str,
    api_key: str,
) -> dict[str, Any]:
    # Segmind v1/seedance-2.5-flash requires HTTP(S) URLs in reference_images
    refs = payload.get("reference_images") or []
    if any(isinstance(u, str) and u.startswith("data:") for u in refs):
        uploaded_urls = _segmind_upload_assets(refs, api_key)
        payload = {**payload, "reference_images": uploaded_urls}

    headers = {
        "x-api-key": api_key,
        "Content-Type": "application/json",
    }
    req = urllib.request.Request(
        endpoint_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=360) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            raw = resp.read()
            req_id = resp.headers.get("x-request-id") or resp.headers.get("request-id") or "segmind_sync"
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Segmind HTTP {err.code} {err.reason}: {detail}") from err

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")

    if "video/" in ctype or (len(raw) > 12 and raw[4:8] == b"ftyp"):
        tmp_mp4.write_bytes(raw)
        tmp_mp4.replace(out_mp4)
        return {"job_id": req_id, "provider": "segmind", "probe": ffprobe_video(out_mp4)}

    data = json.loads(raw.decode("utf-8", errors="replace"))
    video_url = (
        data.get("video_url")
        or data.get("url")
        or (data.get("output") if isinstance(data.get("output"), str) else None)
        or ((data.get("output") or {}).get("url") if isinstance(data.get("output"), dict) else None)
    )
    if video_url:
        urllib.request.urlretrieve(video_url, tmp_mp4)
        tmp_mp4.replace(out_mp4)
        return {"job_id": data.get("request_id") or req_id, "provider": "segmind", "probe": ffprobe_video(out_mp4)}

    poll_url = data.get("poll_url")
    if not poll_url:
        raise RuntimeError(f"Unexpected Segmind JSON response for {slot.clip_id}: {data}")

    delay = 5
    for _ in range(120):
        preq = urllib.request.Request(poll_url, headers={"x-api-key": api_key}, method="GET")
        with urllib.request.urlopen(preq, timeout=60) as presp:
            pctype = (presp.headers.get("Content-Type") or "").lower()
            praw = presp.read()
        if "video/" in pctype or (len(praw) > 12 and praw[4:8] == b"ftyp"):
            tmp_mp4.write_bytes(praw)
            tmp_mp4.replace(out_mp4)
            return {"job_id": data.get("request_id") or req_id, "provider": "segmind", "probe": ffprobe_video(out_mp4)}
        pdata = json.loads(praw.decode("utf-8", errors="replace"))
        status = (pdata.get("status") or "").lower()
        if status in ("completed", "succeeded", "success"):
            vurl = pdata.get("video_url") or pdata.get("output") or pdata.get("url")
            if not vurl:
                raise RuntimeError(f"Segmind poll completed without video url: {pdata}")
            urllib.request.urlretrieve(vurl, tmp_mp4)
            tmp_mp4.replace(out_mp4)
            return {"job_id": data.get("request_id") or req_id, "provider": "segmind", "probe": ffprobe_video(out_mp4)}
        if status in ("failed", "error", "canceled"):
            raise RuntimeError(f"Segmind poll {status}: {pdata}")
        time.sleep(delay)
        delay = min(delay + 2, 15)
    raise TimeoutError(f"Segmind job timed out polling {poll_url}")


def _fal_request(
    url: str,
    fal_key: str,
    payload: dict[str, Any] | None = None,
    zero_retention: bool = True,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Key {fal_key}",
        "Content-Type": "application/json",
    }
    if zero_retention and payload is not None:
        headers["X-Fal-Store-IO"] = "0"
        headers["X-Fal-Object-Lifecycle-Preference"] = json.dumps({"expiration_duration_seconds": 3600})
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=body, headers=headers, method="POST" if body else "GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Fal.ai HTTP {err.code} {err.reason}: {detail}") from err


def _submit_and_poll_fal(
    slot: PromptSlot,
    payload: dict[str, Any],
    out_mp4: Path,
    endpoint_id: str,
    fal_key: str,
) -> dict[str, Any]:
    submit_url = f"{DEFAULT_FAL_QUEUE_BASE}/{endpoint_id.lstrip('/')}"
    res = _fal_request(submit_url, fal_key, payload, zero_retention=True)
    request_id = res.get("request_id")
    status_url = res.get("status_url") or f"{submit_url}/requests/{request_id}/status"
    response_url = res.get("response_url") or f"{submit_url}/requests/{request_id}"
    if not request_id:
        raise RuntimeError(f"Fal.ai returned no request_id for {slot.clip_id}: {res}")

    delay = 5
    for _ in range(180):
        st = _fal_request(status_url, fal_key, payload=None, zero_retention=False)
        status = (st.get("status") or "").upper()
        if status == "COMPLETED":
            final_res = _fal_request(response_url, fal_key, payload=None, zero_retention=False)
            video_obj = final_res.get("video") or (final_res.get("data") or {}).get("video") or {}
            video_url = video_obj.get("url")
            if not video_url:
                raise RuntimeError(f"Fal.ai request {request_id} ({slot.clip_id}) completed without video.url: {final_res}")
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
            urllib.request.urlretrieve(video_url, tmp_mp4)
            tmp_mp4.replace(out_mp4)
            probe = ffprobe_video(out_mp4)
            return {"job_id": request_id, "provider": "fal", "probe": probe}
        if status in ("FAILED", "CANCELLED", "CANCELED"):
            raise RuntimeError(f"Fal.ai request {request_id} ({slot.clip_id}) {status}: {st}")
        time.sleep(delay)
        delay = min(delay + 2, 15)
    raise TimeoutError(f"Fal.ai request {request_id} ({slot.clip_id}) timed out while polling")


def _ark_request(url: str, api_key: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=body, headers=headers, method="POST" if body else "GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ModelArk HTTP {err.code} {err.reason}: {detail}") from err


def _submit_and_poll_modelark(
    slot: PromptSlot,
    payload: dict[str, Any],
    out_mp4: Path,
    base_url: str,
    api_key: str,
) -> dict[str, Any]:
    create_url = f"{base_url.rstrip('/')}/contents/generations/tasks"
    res = _ark_request(create_url, api_key, payload)
    job_id = res.get("id") or res.get("job_id")
    if not job_id:
        raise RuntimeError(f"ModelArk returned no job id for {slot.clip_id}: {res}")

    poll_url = f"{create_url}/{job_id}"
    delay = 5
    for _ in range(180):
        status_res = _ark_request(poll_url, api_key)
        status = (status_res.get("status") or "").lower()
        if status in ("succeeded", "completed"):
            video_url = (
                (status_res.get("content") or {}).get("video_url")
                or (status_res.get("output") or {}).get("video_url")
            )
            if not video_url:
                raise RuntimeError(f"Job {job_id} ({slot.clip_id}) succeeded without video_url: {status_res}")
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
            urllib.request.urlretrieve(video_url, tmp_mp4)
            tmp_mp4.replace(out_mp4)
            probe = ffprobe_video(out_mp4)
            tokens = (status_res.get("usage") or {}).get("total_tokens", 0)
            return {"job_id": job_id, "provider": "modelark", "tokens": tokens, "probe": probe}
        if status in ("failed", "canceled", "expired"):
            raise RuntimeError(f"Job {job_id} ({slot.clip_id}) {status}: {status_res}")
        time.sleep(delay)
        delay = min(delay + 2, 15)
    raise TimeoutError(f"Job {job_id} ({slot.clip_id}) timed out while polling")


def run_personalized_video_slots(
    pkg: FilmPackage,
    order: OrderSpec,
    child_crop_path: Path,
    order_dir: Path,
    dry_run: bool = True,
    max_clips: int = 6,
    allow_reroll: bool = False,
    workers: int = 4,
    slot_filter: str | None = None,
    mock_clips: dict[str, Path] | None = None,
    video_provider: str = "segmind",
) -> dict[str, Any]:
    """
    Prepare, validate, and optionally execute personalized Seedance 2.5 Flash clips
    via Segmind (default), Fal.ai (X-Fal-Store-IO: 0), or BytePlus ModelArk.
    Enforces strict 1-roll-max cache guard and --max-clips hard stop-loss.
    """
    vid_dir = order_dir / "personalized_video"
    vid_dir.mkdir(parents=True, exist_ok=True)

    provider = video_provider.strip().lower()
    if provider not in ("segmind", "fal", "modelark"):
        raise ValueError(f"Unsupported video_provider {video_provider!r}; expected 'segmind', 'fal', or 'modelark'")

    model_id = os.environ.get("ARK_SEEDANCE_FLASH_MODEL") or DEFAULT_FLASH_MODEL
    base_url = os.environ.get("ARK_BASE_URL") or DEFAULT_ARK_BASE_URL
    fal_endpoint = os.environ.get("FAL_SEEDANCE_FLASH_ENDPOINT") or DEFAULT_FAL_ENDPOINT
    segmind_url = os.environ.get("SEGMIND_SEEDANCE_FLASH_URL") or DEFAULT_SEGMIND_URL

    # Preserve exact EDL slot ordering for personalized clips
    ordered_cids = [c.clip_id for c in pkg.clips if c.slot_type == "personalized"]
    if slot_filter:
        wanted = {s.strip() for s in slot_filter.split(",") if s.strip()}
        ordered_cids = [cid for cid in ordered_cids if cid in wanted]
        if not ordered_cids:
            raise ValueError(f"--slot={slot_filter!r} matched no personalized slots in {pkg.film_id}")

    prepared_jobs: list[dict[str, Any]] = []
    clip_paths: dict[str, Path] = {}

    for cid in ordered_cids:
        slot = pkg.prompt_slots[cid]
        rendered = render_personalized_prompt(slot.prompt_template, order)
        validate_prompt_and_refs(slot, rendered, child_crop_path)
        slot_model = os.environ.get("ARK_SEEDANCE_FLASH_MODEL") or slot.model or model_id
        if provider == "fal":
            redacted_payload = build_fal_payload(slot, rendered, child_crop_path, redact_images=True)
        elif provider == "segmind":
            redacted_payload = build_segmind_payload(slot, rendered, child_crop_path, redact_images=True)
        else:
            redacted_payload = build_modelark_payload(slot, rendered, child_crop_path, slot_model, redact_images=True)
        out_mp4 = vid_dir / f"{cid}_{order.slug}_flash.mp4"
        prepared_jobs.append({
            "clip_id": cid,
            "slot": slot,
            "model_id": slot_model,
            "rendered_prompt": rendered,
            "redacted_payload": redacted_payload,
            "out_mp4": out_mp4,
        })

    if dry_run:
        results = []
        for job in prepared_jobs:
            cid = job["clip_id"]
            out_mp4 = job["out_mp4"]
            mode = "dry_run_validated"
            probe = None
            if mock_clips and cid in mock_clips:
                src = mock_clips[cid]
                if not src.is_file():
                    raise FileNotFoundError(f"Missing mock video for {cid}: {src}")
                shutil.copy2(src, out_mp4)
                probe = ffprobe_video(out_mp4)
                clip_paths[cid] = out_mp4
                mode = "mock_local_copied"
            elif out_mp4.is_file():
                probe = ffprobe_video(out_mp4)
                clip_paths[cid] = out_mp4
                mode = "existing_cached"
            results.append({
                "clip_id": cid,
                "status": mode,
                "provider": provider,
                "template": str(job["slot"].template_file),
                "output_mp4": str(out_mp4),
                "payload": job["redacted_payload"],
                "probe": probe,
            })
        plan_path = order_dir / f"{provider}_dryrun_plan.json"
        plan_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        endpoint_str = (
            f"{DEFAULT_FAL_QUEUE_BASE}/{fal_endpoint.lstrip('/')}"
            if provider == "fal"
            else (segmind_url if provider == "segmind" else f"{base_url.rstrip('/')}/contents/generations/tasks")
        )
        return {
            "mode": "dry_run",
            "provider": provider,
            "api_calls": 0,
            "endpoint": endpoint_str,
            "slots": results,
            "clip_paths": {k: str(v) for k, v in clip_paths.items()},
            "plan_path": str(plan_path),
        }

    # Live execution path
    if provider == "fal":
        api_key = os.environ.get("FAL_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing FAL_KEY in environment / .env for live Fal.ai execution")
    elif provider == "segmind":
        api_key = os.environ.get("SEGMIND_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing SEGMIND_API_KEY in environment / .env for live Segmind execution")
    else:
        api_key = os.environ.get("ARK_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing ARK_API_KEY in environment / .env for live ModelArk execution")

    to_submit = []
    skipped = []
    for job in prepared_jobs:
        cid = job["clip_id"]
        out_mp4 = job["out_mp4"]
        if out_mp4.is_file() and not allow_reroll:
            clip_paths[cid] = out_mp4
            skipped.append({
                "clip_id": cid,
                "status": "skipped_existing_1roll_guard",
                "output_mp4": str(out_mp4),
                "probe": ffprobe_video(out_mp4),
            })
            continue
        if len(to_submit) >= max_clips:
            skipped.append({"clip_id": cid, "status": "capped_by_max_clips_stoploss", "output_mp4": str(out_mp4)})
            continue
        to_submit.append(job)

    completed = []
    failed = []
    if to_submit:
        n_workers = max(1, min(workers, len(to_submit)))

        def _exec(job: dict[str, Any]) -> dict[str, Any]:
            if provider == "fal":
                live_payload = build_fal_payload(job["slot"], job["rendered_prompt"], child_crop_path, redact_images=False)
                info = _submit_and_poll_fal(job["slot"], live_payload, job["out_mp4"], fal_endpoint, api_key)
            elif provider == "segmind":
                live_payload = build_segmind_payload(
                    job["slot"], job["rendered_prompt"], child_crop_path, redact_images=False
                )
                info = _submit_and_poll_segmind(job["slot"], live_payload, job["out_mp4"], segmind_url, api_key)
            else:
                live_payload = build_modelark_payload(
                    job["slot"], job["rendered_prompt"], child_crop_path, job["model_id"], redact_images=False
                )
                info = _submit_and_poll_modelark(job["slot"], live_payload, job["out_mp4"], base_url, api_key)
            return {
                "clip_id": job["clip_id"],
                "status": "generated",
                "output_mp4": str(job["out_mp4"]),
                **info,
            }

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_exec, job): job for job in to_submit}
            for fut in as_completed(futs):
                job = futs[fut]
                try:
                    res = fut.result()
                    completed.append(res)
                    clip_paths[job["clip_id"]] = job["out_mp4"]
                except Exception as exc:
                    failed.append({"clip_id": job["clip_id"], "error": str(exc)})

    summary = {
        "mode": "live",
        "provider": provider,
        "api_calls": len(to_submit),
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
        "clip_paths": {k: str(v) for k, v in clip_paths.items()},
    }
    (order_dir / f"{provider}_run_log.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if failed:
        raise RuntimeError(f"{provider} generation failed on {len(failed)} slot(s): {failed}")
    return summary
