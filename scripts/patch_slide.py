#!/usr/bin/env python3
"""
从 merged_v1.json 的片段终点抽取课件帧，并生成 image 任务 JSONL。

默认输入/输出：
    merged_v1.json:
        output_audio/自然语言处理_v1/final_results_v1/merged_v1.json
    multitask.jsonl:
        output_audio/自然语言处理_v1/final_results_v1/multitask.jsonl
    slides:
        output_audio/自然语言处理_v1/final_results_v1/slides/

截图规则：
    end_time = 300 + t0 + start_time + time；t0 为 merged_v1 中的 full_wavs_wo_gt_t0（或旧字段 full_wavs_all_t0），无则 0。
    课时 1、4、5 使用 video/0.mp4，其余课时使用 video/1.mp4。
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = REPO_ROOT / "output_audio" / "自然语言处理_v1" / "final_results_v1"
DEFAULT_MERGED = DEFAULT_RESULTS_DIR / "merged_v1.json"
DEFAULT_MULTITASK = DEFAULT_RESULTS_DIR / "multitask.jsonl"
DEFAULT_COURSE_ROOT = REPO_ROOT / "class_raw" / "自然语言处理"
DEFAULT_SLIDES_DIR = DEFAULT_RESULTS_DIR / "slides"
DEFAULT_VIDEO_OFFSET_SECONDS = 5 * 60

ZERO_MP4_LESSONS = {1, 2, 4, 5}


def require_int(value: Any, field: str, entry_id: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"merged entry id={entry_id!r}: field {field!r} must be an int")
    return value


def require_number(value: Any, field: str, entry_id: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"merged entry id={entry_id!r}: field {field!r} must be a number")
    return float(value)


def load_merged(merged_path: Path) -> list[dict[str, Any]]:
    with merged_path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{merged_path} must contain a JSON list")
    for index, entry in enumerate(data, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"{merged_path}: item #{index} must be a JSON object")
    return data


def video_path_for_lesson(course_root: Path, lesson: int) -> Path:
    video_name = "0.mp4" if lesson in ZERO_MP4_LESSONS else "1.mp4"
    return course_root / f"自然语言处理(第{lesson}讲)" / "video" / video_name


def slide_filename(entry: dict[str, Any]) -> str:
    entry_id = require_int(entry.get("id"), "id", entry.get("id"))
    lesson = require_int(entry.get("课时"), "课时", entry_id)
    segment = require_int(entry.get("片段"), "片段", entry_id)
    return f"lesson_{lesson:02d}_segment_{segment:04d}_id_{entry_id}.jpg"


def extract_frame(ffmpeg: str, video_path: Path, timestamp: float, output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{timestamp:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        "-y",
        str(output_path),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        stderr = result.stderr.strip()
        raise RuntimeError(f"ffmpeg failed for {video_path} at {timestamp:.3f}s: {stderr}")
    if not output_path.exists():
        raise RuntimeError(f"ffmpeg did not create expected image: {output_path}")


def build_slide_index(
    merged_entries: list[dict[str, Any]],
    course_root: Path,
    slides_dir: Path,
    ffmpeg: str,
    video_offset_seconds: float,
    overwrite: bool,
    dry_run: bool,
) -> dict[int, str]:
    slide_by_id: dict[int, str] = {}

    desc = "slides (dry-run)" if dry_run else "slides"
    for entry in tqdm(merged_entries, desc=desc, unit="frame"):
        entry_id = require_int(entry.get("id"), "id", entry.get("id"))
        lesson = require_int(entry.get("课时"), "课时", entry_id)
        start_time = require_number(entry.get("start_time"), "start_time", entry_id)
        duration = require_number(entry.get("time"), "time", entry_id)
        t0_raw = entry.get("full_wavs_wo_gt_t0")
        if t0_raw is None:
            t0_raw = entry.get("full_wavs_all_t0")
        extra = float(t0_raw) if t0_raw is not None else 0.0
        timestamp = video_offset_seconds + extra + start_time + duration

        video_path = video_path_for_lesson(course_root, lesson)
        if not video_path.exists():
            raise FileNotFoundError(f"missing video for merged entry id={entry_id}: {video_path}")

        filename = slide_filename(entry)
        output_path = slides_dir / filename
        relative_image = f"{slides_dir.name}/{filename}"
        slide_by_id[entry_id] = relative_image

        if not dry_run:
            extract_frame(ffmpeg, video_path, timestamp, output_path, overwrite)

    return slide_by_id


def write_image_multitask(multitask_path: Path, output_path: Path, slide_by_id: dict[int, str]) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with multitask_path.open(encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue

            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{multitask_path}: line {line_no} must be a JSON object")

            key = require_int(record.get("key"), "key", f"jsonl line {line_no}")
            image_path = slide_by_id.get(key)
            if image_path is None:
                raise KeyError(f"{multitask_path}: line {line_no} key={key} has no matching merged id")

            record["task"] = "image"
            record["image"] = image_path
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="抽取自然语言处理课件帧并生成 image multitask.jsonl")
    parser.add_argument("--merged", type=Path, default=DEFAULT_MERGED, help="输入 merged_v1.json")
    parser.add_argument("--multitask", type=Path, default=DEFAULT_MULTITASK, help="输入 multitask.jsonl")
    parser.add_argument("--course-root", type=Path, default=DEFAULT_COURSE_ROOT, help="原始课程目录")
    parser.add_argument("--slides-dir", type=Path, default=DEFAULT_SLIDES_DIR, help="输出图片目录")
    parser.add_argument("--out-jsonl", type=Path, default=None, help="输出 image multitask.jsonl")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg 可执行文件")
    parser.add_argument(
        "--video-offset-seconds",
        type=float,
        default=DEFAULT_VIDEO_OFFSET_SECONDS,
        help="merged_v1.json 时间轴相对视频开头的偏移秒数，默认 300 秒",
    )
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的截图")
    parser.add_argument("--dry-run", action="store_true", help="只校验输入并生成 JSONL，不执行 ffmpeg 截图")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_jsonl = args.out_jsonl or (args.slides_dir / "multitask.jsonl")

    merged_entries = load_merged(args.merged)
    slide_by_id = build_slide_index(
        merged_entries=merged_entries,
        course_root=args.course_root,
        slides_dir=args.slides_dir,
        ffmpeg=args.ffmpeg,
        video_offset_seconds=args.video_offset_seconds,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    written = write_image_multitask(args.multitask, out_jsonl, slide_by_id)

    print(f"写出图片任务: {written} 条 -> {out_jsonl}")
    if args.dry_run:
        print("dry-run: 未执行截图")


if __name__ == "__main__":
    main()
