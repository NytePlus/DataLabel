"""
根据 merged.json 从 full_wavs_wo_gt 按课时时间跨度生成 full_wavs，
再从中裁剪 wavs_v1，并写回 audio 与 merged_v1.json。

audio_pipeline 产出：output_audio/<课程>/full_wavs_wo_gt/（无 gt 合并前的整讲 wav）
annotation_pipeline：merged + full_wavs_wo_gt → full_wavs → wavs_v1

用法：
    python3 -m annotation_pipeline.extract_wavs \\
        --merged       merged.json \\
        --full-wo-gt   output_audio/自然语言处理/full_wavs_wo_gt \\
        --full         output_audio/自然语言处理/full_wavs \\
        --out          output_audio/自然语言处理/final_results/wavs_v1 \\
        --course       自然语言处理 \\
        --out-json     merged_v1.json
"""

from __future__ import annotations

import argparse
import json
import os
import wave
from itertools import groupby
from pathlib import Path


def _slice_wav(src: Path, dst: Path, start_s: float, duration_s: float) -> None:
    """从 src 的 start_s 处截取 duration_s 秒，写入 dst。"""
    with wave.open(str(src), "rb") as wf:
        frame_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()

        start_frame = min(int(round(start_s * frame_rate)), total_frames)
        n_frames = min(int(round(duration_s * frame_rate)), total_frames - start_frame)

        wf.setpos(start_frame)
        frames = wf.readframes(n_frames)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as out:
        out.setnchannels(n_channels)
        out.setsampwidth(sampwidth)
        out.setframerate(frame_rate)
        out.writeframes(frames)


def _audio_label_path(course_name: str, out_dir: Path, wav_name: str) -> str:
    """生成 Label Studio 格式的 audio 路径。"""
    return f"/label/data/local-files/?d={course_name}/{out_dir.name}/{wav_name}"


def _lesson_time_span(entries: list[dict]) -> tuple[float, float] | None:
    t0: float | None = None
    t1: float | None = None
    for e in entries:
        st = e.get("start_time")
        du = e.get("time")
        if st is None or du is None:
            continue
        st_f = float(st)
        end_f = st_f + float(du)
        t0 = st_f if t0 is None else min(t0, st_f)
        t1 = end_f if t1 is None else max(t1, end_f)
    if t0 is None or t1 is None or t1 <= t0:
        return None
    return t0, t1


def _synthesize_full_wavs_from_merged(
    entries_sorted: list[dict],
    full_wavs_wo_gt_dir: str,
    full_wavs_dir: str,
    course_name: str,
) -> None:
    """从 full_wavs_wo_gt 截出各课 merged 时间范围，写入 full_wavs；平移 start_time；写 full_wavs_wo_gt_t0。"""
    os.makedirs(full_wavs_dir, exist_ok=True)
    rebuilt = 0
    for keshi, group_iter in groupby(entries_sorted, key=lambda e: e.get("课时")):
        lesson_entries = list(group_iter)
        span = _lesson_time_span(lesson_entries)
        if span is None:
            print(f"[warn] 课时 {keshi} 无法计算 merged 时间跨度，跳过生成 full_wavs")
            continue
        t0, t1 = span
        duration = round(t1 - t0, 3)

        src = os.path.join(full_wavs_wo_gt_dir, f"{course_name}_{keshi}_full.wav")
        dst = os.path.join(full_wavs_dir, f"{course_name}_{keshi}_full.wav")
        if not os.path.exists(src):
            print(
                f"[warn] 找不到 full_wavs_wo_gt 源文件 {os.path.basename(src)}，跳过课时 {keshi}"
            )
            continue
        try:
            _slice_wav(Path(src), Path(dst), t0, duration)
        except Exception as exc:  # noqa: BLE001
            print(f"[error] 写出 {os.path.basename(dst)} 失败 (课时 {keshi}): {exc}")
            continue

        for e in lesson_entries:
            st = e.get("start_time")
            if st is None:
                continue
            e["full_wavs_wo_gt_t0"] = round(t0, 3)
            e["start_time"] = round(float(st) - t0, 3)
        rebuilt += 1
        print(f"[info] full_wavs 已由 merged 自 wo_gt 生成: 课时 {keshi} span=({t0:.3f},{t1:.3f})s")

    print(f"[info] 共 {rebuilt} 个课时的 full_wavs 已写入 {full_wavs_dir}")


def extract(
    merged_path: str,
    full_wavs_dir: str,
    out_dir: str,
    course_name: str,
    out_json_path: str | None = None,
    full_wavs_wo_gt_dir: str | None = None,
) -> None:
    with open(merged_path, encoding="utf-8") as f:
        entries: list[dict] = json.load(f)

    # 按课时分组，组内按片段排序（片段号已由 merge 重排）
    entries_sorted = sorted(entries, key=lambda e: (e.get("课时", 0), e.get("片段", 0)))

    if full_wavs_wo_gt_dir:
        if not os.path.isdir(full_wavs_wo_gt_dir):
            raise FileNotFoundError(f"full_wavs_wo_gt 目录不存在: {full_wavs_wo_gt_dir}")
        _synthesize_full_wavs_from_merged(
            entries_sorted, full_wavs_wo_gt_dir, full_wavs_dir, course_name
        )

    total = len(entries_sorted)
    done = 0
    skipped = 0

    for keshi, group_iter in groupby(entries_sorted, key=lambda e: e.get("课时")):
        full_wav = os.path.join(full_wavs_dir, f"{course_name}_{keshi}_full.wav")

        if not os.path.exists(full_wav):
            group = list(group_iter)
            wav_name = os.path.basename(full_wav)
            print(f"[warn] 找不到 {wav_name}，跳过课时 {keshi} 共 {len(group)} 条")
            skipped += len(group)
            continue

        for entry in group_iter:
            local_idx = entry.get("片段")
            start_s = entry.get("start_time")
            duration_s = entry.get("time")
            if start_s is None or duration_s is None:
                print(f"[warn] 缺少时间字段，跳过: 课时{keshi} 片段{local_idx}")
                skipped += 1
                continue

            wav_name = f"{course_name}_{keshi}_{local_idx:04d}.wav"
            dst_path = os.path.join(out_dir, wav_name)
            
            try:
                _slice_wav(Path(full_wav), Path(dst_path), start_s, duration_s)
            except Exception as exc:
                print(f"[error] {wav_name}: {exc}")
                skipped += 1
                continue

            # 写回 audio 字段
            entry["audio"] = _audio_label_path(course_name, Path(out_dir), wav_name)

            done += 1
            if done % 100 == 0:
                print(f"  进度: {done}/{total - skipped}")

    print(f"完成: {done} 个音频已写入 {out_dir}，跳过 {skipped} 条")

    # 写出更新后的 JSON
    if out_json_path is None:
        # 使用 os.path 替代 pathlib 的 .parent 和 .stem
        dirname = os.path.dirname(merged_path)
        basename = os.path.basename(merged_path)
        stem, _ = os.path.splitext(basename)
        out_json_path = os.path.join(dirname, f"{stem}_extracted.json")
        
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(entries_sorted, f, ensure_ascii=False, indent=2)
    print(f"JSON 已写出: {out_json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="由 full_wavs_wo_gt + merged 生成 full_wavs，再导出 wavs_v1"
    )
    parser.add_argument("--merged", required=True, type=Path, help="merged.json")
    parser.add_argument(
        "--full-wo-gt",
        type=Path,
        default=None,
        help="audio_pipeline 产出的 full_wavs_wo_gt 目录；若省略则直接使用 --full",
    )
    parser.add_argument(
        "--full",
        required=True,
        type=Path,
        help="用于切片 wavs_v1 的 full_wavs 目录（可由本脚本从 wo_gt 生成）",
    )
    parser.add_argument("--out", required=True, type=Path, help="wavs_v1 输出目录")
    parser.add_argument("--course", required=True, help="课程名")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    extract(
        str(args.merged),
        str(args.full),
        str(args.out),
        args.course,
        str(args.out_json) if args.out_json else None,
        str(args.full_wo_gt) if args.full_wo_gt else None,
    )


if __name__ == "__main__":
    main()
