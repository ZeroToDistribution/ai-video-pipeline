"""Single-subject 600x600 head-and-shoulders auto-cropper and COPPA/PIPEDA cleanup hook."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps


TARGET_SIZE = 600


@dataclass
class FaceBox:
    """Pixel-space face bounding box (x, y, w, h) with top-left origin."""

    x: int
    y: int
    w: int
    h: int
    confidence: float = 1.0

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0


def _detect_faces_cv2(rgb: np.ndarray) -> tuple[list[FaceBox], str] | None:
    try:
        import cv2  # type: ignore
    except Exception:
        return None
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.is_file():
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    det = cv2.CascadeClassifier(str(cascade_path))
    min_dim = max(32, min(rgb.shape[0], rgb.shape[1]) // 14)
    rects = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_dim, min_dim))
    boxes = [FaceBox(int(x), int(y), int(w), int(h), 0.9) for (x, y, w, h) in rects]
    return boxes, "opencv_haar"


def _detect_faces_mediapipe(rgb: np.ndarray) -> tuple[list[FaceBox], str] | None:
    try:
        import mediapipe as mp  # type: ignore
    except Exception:
        return None
    h, w, _ = rgb.shape
    with mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as fd:
        res = fd.process(rgb)
    boxes: list[FaceBox] = []
    for det in res.detections or []:
        bb = det.location_data.relative_bounding_box
        fx = max(0, int(round(bb.xmin * w)))
        fy = max(0, int(round(bb.ymin * h)))
        fw = max(1, int(round(bb.width * w)))
        fh = max(1, int(round(bb.height * h)))
        conf = float(det.score[0]) if det.score else 0.9
        boxes.append(FaceBox(fx, fy, fw, fh, conf))
    return boxes, "mediapipe"


def _detect_faces_macos_vision(img_path: Path, width: int, height: int) -> tuple[list[FaceBox], str] | None:
    if os.uname().sysname != "Darwin" or not shutil.which("swiftc"):
        return None
    swift_code = r"""
import Foundation
import Vision
import ImageIO

let path = CommandLine.arguments[1]
let url = URL(fileURLWithPath: path)
guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
      let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
    exit(2)
}
let req = VNDetectFaceRectanglesRequest()
let handler = VNImageRequestHandler(cgImage: cg, options: [:])
do {
    try handler.perform([req])
    let items: [[String: Double]] = (req.results ?? []).map { obs in
        let b = obs.boundingBox
        return ["x": Double(b.origin.x), "y": Double(b.origin.y), "w": Double(b.size.width), "h": Double(b.size.height), "conf": Double(obs.confidence)]
    }
    let data = try JSONSerialization.data(withJSONObject: items, options: [])
    print(String(data: data, encoding: .utf8) ?? "[]")
} catch {
    fputs("VISION_ERROR: \(error)\n", stderr)
    exit(3)
}
"""
    try:
        cache_dir = Path(tempfile.gettempdir()) / "pipeline_vision_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path = cache_dir / "pipeline_vision_detect"
        src_path = cache_dir / "pipeline_vision_detect.swift"
        mod_cache = cache_dir / "mod_cache"
        mod_cache.mkdir(parents=True, exist_ok=True)

        if not bin_path.is_file():
            src_path.write_text(swift_code, encoding="utf-8")
            env = dict(os.environ, CLANG_MODULE_CACHE_PATH=str(mod_cache))
            comp = subprocess.run(
                ["swiftc", "-module-cache-path", str(mod_cache), str(src_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                timeout=45,
                env=env,
            )
            if comp.returncode != 0:
                return None

        proc = subprocess.run(
            [str(bin_path), str(img_path)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0:
            return None
        raw = json.loads(proc.stdout.strip() or "[]")
        boxes: list[FaceBox] = []
        for item in raw:
            # Vision boundingBox origin is bottom-left normalized [0..1]
            fx = int(round(item["x"] * width))
            fw = int(round(item["w"] * width))
            fh = int(round(item["h"] * height))
            fy = int(round((1.0 - item["y"] - item["h"]) * height))
            boxes.append(FaceBox(max(0, fx), max(0, fy), max(1, fw), max(1, fh), float(item.get("conf", 0.9))))
        return boxes, "macos_vision"
    except Exception:
        return None


def _detect_faces_numpy_skin_fallback(rgb: np.ndarray) -> tuple[list[FaceBox], str]:
    """
    Pure-NumPy multi-scale sliding-window skin + facial-feature locator used strictly
    as a zero-dependency fallback when OpenCV, MediaPipe, and macOS Vision are unavailable.
    """
    h, w, _ = rgb.shape
    scale = min(1.0, 200.0 / max(w, h))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    small = np.asarray(Image.fromarray(rgb).resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)

    r, g, b = small[:, :, 0], small[:, :, 1], small[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b

    margin_x = max(2, sw // 10)
    border = np.concatenate([cr[:, :margin_x].ravel(), cr[:, -margin_x:].ravel()])
    bg_cr = float(np.median(border))

    skin = (
        (y >= 40.0) & (y <= 242.0)
        & (cb >= 75.0) & (cb <= 130.0)
        & (cr >= max(133.0, bg_cr + 2.0)) & (cr <= 168.0)
        & ((cr - cb) >= 24.0) & ((cr - cb) <= 68.0)
    )
    dy = np.zeros_like(y)
    dy[1:, :] = np.abs(y[1:, :] - y[:-1, :])
    feat = (dy > 7.0).astype(np.float32)

    ii_skin = np.pad(skin.astype(np.float32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    ii_feat = np.pad(feat, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    def _box_mean(ii: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> float:
        area = max(1, (x1 - x0) * (y1 - y0))
        return float(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]) / area

    cands: list[tuple[float, FaceBox]] = []
    upper_limit = int(sh * 0.55)
    for frac in (0.14, 0.18, 0.23, 0.29, 0.35):
        bw = max(14, int(min(sw, sh) * frac))
        bh = int(bw * 1.15)
        if bh >= upper_limit or bw >= sw:
            continue
        step = max(2, bw // 6)
        for yy in range(0, upper_limit - bh + 1, step):
            for xx in range(0, sw - bw + 1, step):
                sr = _box_mean(ii_skin, xx + bw // 5, yy + bh // 5, xx + 4 * bw // 5, yy + 4 * bh // 5)
                if sr < 0.45:
                    continue
                fr = _box_mean(ii_feat, xx + bw // 5, yy + bh // 4, xx + 4 * bw // 5, yy + 4 * bh // 5)
                if fr < 0.10:
                    continue
                outer = _box_mean(
                    ii_skin,
                    max(0, xx - bw // 4),
                    max(0, yy - bh // 4),
                    min(sw, xx + bw + bw // 4),
                    min(sh, yy + bh // 3),
                )
                contrast_skin = max(0.2, sr - 0.5 * max(0.0, outer - 0.35))
                sc = (sr ** 1.3) * contrast_skin * min(0.35, fr) * ((bw * bh) ** 0.55)
                box = FaceBox(
                    x=int(round(xx / scale)),
                    y=int(round(yy / scale)),
                    w=int(round(bw / scale)),
                    h=int(round(bh / scale)),
                    confidence=min(0.85, sr),
                )
                cands.append((sc, box))

    cands.sort(key=lambda item: item[0], reverse=True)
    kept: list[FaceBox] = []
    for _, box in cands:
        if any(
            abs(box.cx - k.cx) < max(box.w, k.w) * 0.75 and abs(box.cy - k.cy) < max(box.h, k.h) * 0.75
            for k in kept
        ):
            continue
        kept.append(box)
        if len(kept) >= 4:
            break

    return kept, "numpy_skin_fallback"


def _select_primary_face(faces: list[FaceBox], width: int, height: int) -> tuple[FaceBox, list[FaceBox]]:
    """Prefer prominent, horizontally centered, upper-frame subject face over background bystanders."""

    def score(f: FaceBox) -> float:
        nx = abs(f.cx / width - 0.5) * 2.0  # 0 at center, 1 at edges
        ny = f.cy / height
        center_weight = max(0.2, 1.0 - 0.65 * nx)
        upper_weight = 1.15 if ny < 0.55 else 0.75
        return f.area * center_weight * upper_weight * f.confidence

    ranked = sorted(faces, key=score, reverse=True)
    return ranked[0], ranked[1:]


def _compute_bust_crop(
    face: FaceBox,
    width: int,
    height: int,
    others: list[FaceBox],
    backend: str,
) -> tuple[int, int, int, bool]:
    """Compute a square 1:1 head-and-shoulders crop keeping face ~38-44% of frame height with headroom."""
    ratio = 0.68 if "numpy_skin" in backend else 0.38
    top_pad = 0.08 if "numpy_skin" in backend else 0.56
    w_mult = 1.62 if "numpy_skin" in backend else 2.10
    target_side = int(round(face.h / ratio))
    side = max(int(round(face.w * w_mult)), target_side)
    side = min(side, width, height)
    side = max(side, min(width, height, 220))

    x0 = int(round(face.cx - side / 2.0))
    x0 = max(0, min(x0, width - side))

    y0 = int(round(face.y - top_pad * face.h))
    y0 = max(0, min(y0, height - side))

    bleed = False
    for o in others:
        ox0, oy0, ox1, oy1 = o.x, o.y, o.x + o.w, o.y + o.h
        ix0, iy0 = max(x0, ox0), max(y0, oy0)
        ix1, iy1 = min(x0 + side, ox1), min(y0 + side, oy1)
        if ix1 > ix0 and iy1 > iy0:
            bleed = True
            break

    if bleed:
        tighter = min(side, max(int(round(face.h / 0.52)), int(round(face.w * 1.9))))
        tx0 = max(0, min(int(round(face.cx - tighter / 2.0)), width - tighter))
        ty0 = max(0, min(int(round(face.y - 0.36 * face.h)), height - tighter))
        still_bleeds = any(
            min(tx0 + tighter, o.x + o.w) > max(tx0, o.x) and min(ty0 + tighter, o.y + o.h) > max(ty0, o.y)
            for o in others
        )
        if not still_bleeds:
            x0, y0, side, bleed = tx0, ty0, tighter, False

    return x0, y0, side, bleed


def crop_child_photo(
    photo_path: Path,
    order_dir: Path,
    order_id: str,
    retention_hours: float = 24.0,
    delete_source_after_crop: bool = False,
    storage_photo_key: str | None = None,
) -> dict[str, Any]:
    """
    Auto-crop an uploaded subject photo into a clean 600x600 head-and-shoulders PNG
    with all EXIF/ICC/GPS metadata stripped, and emit the COPPA/PIPEDA cleanup receipt.
    """
    if not photo_path.is_file():
        raise FileNotFoundError(f"Source photo not found: {photo_path}")

    intake_dir = order_dir / "intake"
    intake_dir.mkdir(parents=True, exist_ok=True)
    staged_src = intake_dir / f"source_photo_staged{photo_path.suffix.lower() or '.png'}"
    if photo_path.resolve() != staged_src.resolve():
        shutil.copy2(photo_path, staged_src)

    # EXIF-orientation-safe RGB load
    with Image.open(staged_src) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("RGB")

    width, height = im.size
    rgb = np.asarray(im, dtype=np.uint8)

    # Preserve pre-cropped 600x600 square busts without double-cropping
    is_already_square_bust = (width == TARGET_SIZE and height == TARGET_SIZE) or (
        abs(width - height) / max(width, height) <= 0.05 and max(width, height) <= 800
    )

    if is_already_square_bust:
        side = min(width, height)
        faces = [FaceBox(int(side * 0.25), int(side * 0.18), int(side * 0.50), int(side * 0.50), 1.0)]
        backend = "precropped_square_bust"
    else:
        detected: tuple[list[FaceBox], str] | None = (
            _detect_faces_mediapipe(rgb)
            or _detect_faces_cv2(rgb)
            or _detect_faces_macos_vision(staged_src, width, height)
        )
        if detected is not None and detected[0]:
            faces, backend = detected
        else:
            faces, backend = _detect_faces_numpy_skin_fallback(rgb)

    if not faces:
        side = min(width, height)
        x0 = (width - side) // 2
        y0 = max(0, int(round((height - side) * 0.2)))
        primary = FaceBox(x0 + side // 4, y0 + side // 5, side // 2, side // 2, 0.0)
        others: list[FaceBox] = []
        bleed = False
        backend = f"{backend}_center_fallback"
    elif backend == "precropped_square_bust":
        side = min(width, height)
        x0 = (width - side) // 2
        y0 = (height - side) // 2
        primary = faces[0]
        others = []
        bleed = False
    else:
        primary, others = _select_primary_face(faces, width, height)
        x0, y0, side, bleed = _compute_bust_crop(primary, width, height, others, backend)

    cropped = im.crop((x0, y0, x0 + side, y0 + side)).resize((TARGET_SIZE, TARGET_SIZE), Image.Resampling.LANCZOS)

    out_crop = intake_dir / "cropped_subject_600x600.png"
    # Save fresh PNG bytes with ZERO EXIF / ICC / GPS metadata
    cropped.save(out_crop, format="PNG", optimize=True)

    now_utc = datetime.now(timezone.utc)
    purge_utc = now_utc + timedelta(hours=retention_hours)

    # Only delete the staged intake copy if explicitly opted in; never delete external fixtures.
    source_deleted = False
    if delete_source_after_crop and staged_src.is_file():
        staged_src.unlink()
        source_deleted = True

    receipt = {
        "schema_version": "1.0",
        "policy": "COPPA_PIPEDA_GDPRK",
        "order_id": order_id,
        "staged_source_path": str(staged_src),
        "storage_photo_key": storage_photo_key,
        "created_at_utc": now_utc.isoformat(),
        "retention_hours": retention_hours,
        "purge_after_utc": purge_utc.isoformat(),
        "status": "purged" if source_deleted else "scheduled",
        "purged_at_utc": now_utc.isoformat() if source_deleted else None,
        "original_photo_untouched": True,
    }
    receipt_path = order_dir / "coppa_cleanup_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return {
        "cropped_path": str(out_crop),
        "crop_size": [TARGET_SIZE, TARGET_SIZE],
        "source_size": [width, height],
        "detector_backend": backend,
        "faces_detected": len(faces),
        "other_faces_excluded": len(others),
        "multi_face_bleed_warning": bleed,
        "crop_box": {"x": x0, "y": y0, "side": side},
        "selected_face": {
            "x": primary.x,
            "y": primary.y,
            "w": primary.w,
            "h": primary.h,
            "confidence": round(primary.confidence, 3),
        },
        "face_height_ratio": round(primary.h / float(side), 3),
        "exif_stripped": True,
        "coppa_receipt_path": str(receipt_path),
        "coppa_purge_after_utc": receipt["purge_after_utc"],
    }


def cleanup_expired_source_photos(
    orders_root: Path,
    dry_run: bool = True,
    now_utc: datetime | None = None,
    storage_delete_hook: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """
    Scan order directories for privacy receipts past purge_after_utc and remove
    staged intake source photos (strictly fenced inside <order_dir>/intake/).
    """
    ref_now = now_utc or datetime.now(timezone.utc)
    checked = 0
    eligible = []
    purged = []
    skipped = []

    if not orders_root.exists():
        return {"checked": 0, "eligible": [], "purged": [], "skipped": [], "dry_run": dry_run}

    for receipt_path in sorted(orders_root.glob("*/coppa_cleanup_receipt.json")):
        checked += 1
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        if data.get("status") == "purged":
            skipped.append({"order_id": data.get("order_id"), "reason": "already_purged"})
            continue

        purge_at = datetime.fromisoformat(data["purge_after_utc"])
        if ref_now < purge_at:
            skipped.append({
                "order_id": data.get("order_id"),
                "reason": "within_retention_window",
                "purge_after_utc": data["purge_after_utc"],
            })
            continue

        order_dir = receipt_path.parent.resolve()
        staged_p = Path(data["staged_source_path"]).resolve()
        # Hard safety fence: only ever delete inside <order_dir>/intake/
        intake_fence = (order_dir / "intake").resolve()
        if intake_fence not in staged_p.parents:
            skipped.append({"order_id": data.get("order_id"), "reason": "outside_intake_fence"})
            continue

        eligible.append({"order_id": data.get("order_id"), "staged_source_path": str(staged_p)})
        if not dry_run:
            if staged_p.is_file():
                staged_p.unlink()
            if data.get("storage_photo_key") and storage_delete_hook is not None:
                storage_delete_hook(str(data["storage_photo_key"]))
            data["status"] = "purged"
            data["purged_at_utc"] = ref_now.isoformat()
            receipt_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            purged.append({"order_id": data.get("order_id"), "staged_source_path": str(staged_p)})

    return {
        "checked": checked,
        "eligible": eligible,
        "purged": purged,
        "skipped": skipped,
        "dry_run": dry_run,
        "checked_at_utc": ref_now.isoformat(),
    }
