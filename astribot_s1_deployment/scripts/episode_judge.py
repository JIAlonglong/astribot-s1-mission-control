#!/usr/bin/env python3
"""Autonomous VLM + local visual fallback success/failure judge for S1 rollouts.

Evaluates the final head-camera frame (optionally paired with the initial frame)
to judge whether the task succeeded within the rollout time budget.
Human labels via `run.sh label` always override automated verdicts.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np


def _encode_resized_jpeg_b64(path: Path, max_width: int = 768) -> str:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError(f"JPEG 编码失败: {path}")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace:
            text = brace.group(0)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("VLM response JSON must be an object")
    return data


def _build_judge_prompt(task_prompt: str, has_init: bool) -> str:
    img_desc = (
        "Image 1 is the initial tabletop view before execution. Image 2 is the final tabletop view at the end of execution."
        if has_init
        else "The image is the final tabletop view from the robot's head camera at the end of execution."
    )
    return (
        f"You are evaluating a real-robot manipulation rollout on a white tabletop.\n"
        f"Task instruction: \"{task_prompt}\"\n"
        f"{img_desc}\n"
        "Determine carefully whether the robot SUCCEEDED in completing the task by the final frame "
        "(for 'put the purple block into the cup', the purple block must no longer be lying outside on the table "
        "and should be inside the yellow cup, with the cup upright).\n"
        "Respond with ONLY a valid JSON object with keys:\n"
        '{"success": true or false, "confidence": 0.0 to 1.0, "reason": "brief factual observation"}'
    )


def judge_via_openai_vlm(
    final_image: Path,
    task_prompt: str,
    *,
    init_image: Optional[Path] = None,
    api_url: str,
    api_key: str,
    model: str,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    images: List[Tuple[str, Path]] = []
    if init_image is not None and init_image.is_file():
        images.append(("init", init_image))
    images.append(("final", final_image))

    content: List[Dict[str, Any]] = [
        {"type": "text", "text": _build_judge_prompt(task_prompt, len(images) == 2)}
    ]
    for _, img_path in images:
        b64 = _encode_resized_jpeg_b64(img_path)
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        )

    endpoint = api_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = endpoint + "/chat/completions"

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": 256,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw_text = body["choices"][0]["message"]["content"]
    parsed = _extract_json_object(raw_text)
    return {
        "method": "vlm_openai",
        "model": model,
        "endpoint": endpoint,
        "success": bool(parsed["success"]),
        "confidence": float(parsed.get("confidence", 0.0)),
        "reason": str(parsed.get("reason", "")),
        "raw_response": raw_text,
        "judged_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def judge_via_anthropic_vlm(
    final_image: Path,
    task_prompt: str,
    *,
    init_image: Optional[Path] = None,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    images: List[Tuple[str, Path]] = []
    if init_image is not None and init_image.is_file():
        images.append(("init", init_image))
    images.append(("final", final_image))

    content: List[Dict[str, Any]] = []
    for _, img_path in images:
        b64 = _encode_resized_jpeg_b64(img_path)
        content.append(
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
            }
        )
    content.append(
        {"type": "text", "text": _build_judge_prompt(task_prompt, len(images) == 2)}
    )

    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/v1/messages"):
        endpoint = endpoint + "/v1/messages"

    payload = {
        "model": model,
        "max_tokens": 256,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": content}],
    }
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    if api_key:
        headers["x-api-key"] = api_key
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    parts = body.get("content", [])
    raw_text = "\n".join(p.get("text", "") for p in parts if p.get("type") == "text").strip()
    parsed = _extract_json_object(raw_text)
    return {
        "method": "vlm_anthropic",
        "model": model,
        "endpoint": endpoint,
        "success": bool(parsed["success"]),
        "confidence": float(parsed.get("confidence", 0.0)),
        "reason": str(parsed.get("reason", "")),
        "raw_response": raw_text,
        "judged_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _detect_cup_and_purple(bgr: np.ndarray) -> Dict[str, Any]:
    """Detect yellow cup and purple block regions on the white tabletop in head view."""
    import cv2

    h, w = bgr.shape[:2]
    # Normalize image width to 640px so pixel area thresholds are resolution-independent.
    if w != 640 and w > 0:
        scale = 640.0 / float(w)
        bgr = cv2.resize(bgr, (640, max(2, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]
    # Focus on the tabletop workspace (ignore top background desk edge).
    y0, y1 = int(h * 0.12), int(h * 0.96)
    roi = bgr[y0:y1, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # White/bright tabletop mask (low saturation, high value) -> largest component
    table_raw = cv2.inRange(hsv, np.array([0, 0, 125]), np.array([180, 65, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    table_closed = cv2.morphologyEx(table_raw, cv2.MORPH_CLOSE, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(table_closed)
    if num_labels > 1:
        best_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        table_mask = np.zeros_like(table_closed)
        table_mask[labels == best_label] = 255
        # Fill holes inside tabletop (cup & blocks sit inside the tabletop contour!)
        contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(table_mask, contours, -1, 255, thickness=cv2.FILLED)
    else:
        table_mask = np.full(roi.shape[:2], 255, dtype=np.uint8)

    # Yellow/olive cup mask inside tabletop
    cup_mask = cv2.inRange(hsv, np.array([18, 45, 55]), np.array([42, 255, 225]))
    cup_mask = cv2.bitwise_and(cup_mask, table_mask)
    cup_mask = cv2.morphologyEx(
        cup_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    cup_mask = cv2.morphologyEx(
        cup_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    )
    c_num, c_labels, c_stats, c_cent = cv2.connectedComponentsWithStats(cup_mask)
    cup_box = None
    cup_area = 0
    cup_region = np.zeros_like(cup_mask)
    if c_num > 1:
        best_c = 1 + int(np.argmax(c_stats[1:, cv2.CC_STAT_AREA]))
        cup_area = int(c_stats[best_c, cv2.CC_STAT_AREA])
        cx, cy, cw, ch = (
            int(c_stats[best_c, cv2.CC_STAT_LEFT]),
            int(c_stats[best_c, cv2.CC_STAT_TOP]),
            int(c_stats[best_c, cv2.CC_STAT_WIDTH]),
            int(c_stats[best_c, cv2.CC_STAT_HEIGHT]),
        )
        cup_box = [cx, cy + y0, cx + cw, cy + ch + y0]
        cup_region[c_labels == best_c] = 255
        # Dilate slightly so the cup opening/interior is covered
        cup_contours, _ = cv2.findContours(
            cup_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(cup_region, cup_contours, -1, 255, thickness=cv2.FILLED)
        cup_region = cv2.dilate(
            cup_region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )

    # Purple block mask inside tabletop (hue ~110..155 in OpenCV 0..179 scale, moderate sat)
    purple_mask = cv2.inRange(hsv, np.array([108, 28, 35]), np.array([158, 220, 220]))
    purple_mask = cv2.bitwise_and(purple_mask, table_mask)
    purple_mask = cv2.morphologyEx(
        purple_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    # Remove tiny noise speckles (< 40 px)
    p_num, p_labels, p_stats, _ = cv2.connectedComponentsWithStats(purple_mask)
    clean_purple = np.zeros_like(purple_mask)
    for lbl in range(1, p_num):
        if int(p_stats[lbl, cv2.CC_STAT_AREA]) >= 40:
            clean_purple[p_labels == lbl] = 255

    purple_outside = cv2.bitwise_and(clean_purple, cv2.bitwise_not(cup_region))
    purple_inside = cv2.bitwise_and(clean_purple, cup_region)
    outside_px = int(np.count_nonzero(purple_outside))
    inside_px = int(np.count_nonzero(purple_inside))
    return {
        "cup_area_px": cup_area,
        "cup_box_xyxy": cup_box,
        "purple_outside_cup_px": outside_px,
        "purple_inside_cup_px": inside_px,
    }


def judge_via_hsv_fallback(
    final_image: Path,
    task_prompt: str,
    *,
    init_image: Optional[Path] = None,
) -> Dict[str, Any]:
    """Deterministic offline HSV tabletop detector (fallback when VLM API is unavailable)."""
    import cv2

    final_bgr = cv2.imread(str(final_image), cv2.IMREAD_COLOR)
    if final_bgr is None:
        raise FileNotFoundError(f"无法读取终帧图像: {final_image}")
    final_m = _detect_cup_and_purple(final_bgr)

    init_m = None
    if init_image is not None and init_image.is_file():
        init_bgr = cv2.imread(str(init_image), cv2.IMREAD_COLOR)
        if init_bgr is not None:
            init_m = _detect_cup_and_purple(init_bgr)

    cup_ok = final_m["cup_area_px"] >= 500
    outside_final = final_m["purple_outside_cup_px"]
    if init_m is not None and init_m["purple_outside_cup_px"] >= 150:
        outside_init = init_m["purple_outside_cup_px"]
        ratio = outside_final / float(outside_init)
        # If >= 75% of the tabletop purple block disappeared while the yellow cup stays upright
        # (and absolute residual outside-cup purple pixels <= 120), it landed inside the cup.
        success = bool(cup_ok and ratio <= 0.25 and outside_final <= 120)
        reason = (
            f"桌面杯外紫色像素由 {outside_init}px 降至 {outside_final}px（剩余 {ratio:.1%}），"
            f"黄色水杯面积 {final_m['cup_area_px']}px（{'判定已入杯' if success else '紫色积木仍在杯外桌面'}）。"
        )
        confidence = 0.85 if (ratio <= 0.1 or ratio >= 0.6) else 0.6
    else:
        success = bool(cup_ok and outside_final <= 80)
        reason = (
            f"终帧杯外紫色像素 {outside_final}px，黄色水杯面积 {final_m['cup_area_px']}px"
            f"（{'未见桌面残留紫色积木，判定入杯' if success else '桌面杯外仍检测到紫色积木'}）。"
        )
        confidence = 0.7 if cup_ok else 0.3

    return {
        "method": "hsv_cup_fallback",
        "task_prompt": task_prompt,
        "success": success,
        "confidence": confidence,
        "reason": reason,
        "metrics": {"init": init_m, "final": final_m},
        "judged_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def judge_episode(
    final_image: Path,
    task_prompt: str,
    *,
    init_image: Optional[Path] = None,
    mode: str = "auto",
    vlm_url: Optional[str] = None,
    vlm_api_key: Optional[str] = None,
    vlm_model: Optional[str] = None,
    timeout: float = 25.0,
) -> Dict[str, Any]:
    """Judge episode success via VLM API (OpenAI or Anthropic) or local visual fallback."""
    final_image = Path(final_image)
    if mode == "none":
        return {
            "method": "none",
            "success": None,
            "confidence": 0.0,
            "reason": "未启用自动判定",
            "judged_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    if mode == "heuristic":
        return judge_via_hsv_fallback(final_image, task_prompt, init_image=init_image)

    errors: List[str] = []

    # 1. Try OpenAI-compatible VLM endpoint if explicitly provided or in env
    oa_url = vlm_url or os.environ.get("VLM_API_URL") or os.environ.get("OPENAI_BASE_URL")
    oa_key = vlm_api_key or os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    oa_model = vlm_model or os.environ.get("VLM_MODEL") or "gpt-4o-mini"
    if oa_url:
        try:
            return judge_via_openai_vlm(
                final_image,
                task_prompt,
                init_image=init_image,
                api_url=oa_url,
                api_key=oa_key,
                model=oa_model,
                timeout=timeout,
            )
        except (HTTPError, URLError, TimeoutError, OSError, ValueError, KeyError) as exc:
            errors.append(f"openai_vlm: {exc}")

    # 2. Try Anthropic-compatible Vision API if configured in env
    anth_url = os.environ.get("ANTHROPIC_BASE_URL")
    anth_key = (
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or ""
    )
    anth_model = vlm_model or os.environ.get("VLM_ANTHROPIC_MODEL") or "claude-sonnet-4-20250514"
    if anth_url and anth_key:
        try:
            return judge_via_anthropic_vlm(
                final_image,
                task_prompt,
                init_image=init_image,
                base_url=anth_url,
                api_key=anth_key,
                model=anth_model,
                timeout=timeout,
            )
        except (HTTPError, URLError, TimeoutError, OSError, ValueError, KeyError) as exc:
            errors.append(f"anthropic_vlm: {exc}")

    if mode == "vlm":
        detail = "; ".join(errors) if errors else "未配置 VLM_API_URL / ANTHROPIC_BASE_URL"
        raise RuntimeError(f"VLM 判定失败: {detail}")

    # auto mode: fall back cleanly to deterministic HSV cup detector and note VLM errors
    result = judge_via_hsv_fallback(final_image, task_prompt, init_image=init_image)
    if errors:
        result["vlm_errors"] = errors
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("final_image", type=Path, help="终帧头相机图像（如 final_head.jpg）")
    parser.add_argument("--init-image", type=Path, default=None, help="初始头相机图像（可选）")
    parser.add_argument("--prompt", default="put the purple block into the cup.")
    parser.add_argument("--mode", choices=("auto", "vlm", "heuristic", "none"), default="auto")
    parser.add_argument("--vlm-url", default=None)
    parser.add_argument("--vlm-model", default=None)
    args = parser.parse_args(argv)

    result = judge_episode(
        args.final_image,
        args.prompt,
        init_image=args.init_image,
        mode=args.mode,
        vlm_url=args.vlm_url,
        vlm_model=args.vlm_model,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
