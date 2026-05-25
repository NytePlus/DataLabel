from __future__ import annotations

import json
import re
import shutil
import wave
from pathlib import Path
from typing import List

from .audio_segment import AudioSegmenter, AudioExtractionError, VadSegmenter
from .directory_structure import CourseVideoLocator


def process_course(
    course_root: Path,
    output_root: Path,
    locator: CourseVideoLocator,
    segmenter: AudioSegmenter,
) -> List[Path]:
    """完整流水线：

    1. 使用目录 locator 找出课程所有视频（按时间/顺序）
    2. 对每个视频：
       - 抽取音频
       - 做将人声切成 <=10s 的句子级 wav 段
    3. 将所有切分音频**重命名并集中**保存到 ``output_root`` 目录下
       （约定形如 ``output_audio/${课程名}``），命名规则为：

           课程名_课时_4位编号.wav

       例如：``自然语言处理_1_0001.wav``。

    4. 在 ``output_root`` 下生成 ``meta.json``，结构为：

        {
          "课程名": "...",
          "total_time": 0.0,
          "audio_num": 0,
          "课时": [
            {
              "课时": 1,
              "音频": [
                {"name": "...", "path": "output_audio/课程名/...", "time": 0.0}
              ]
            }
          ]
        }

    5. 同时生成 ``task`` 目录，用于导出 Label Studio 本地音频和字幕预测文本。
       每个音频对应一个单独的 json 文件。
    6. 整讲 wav（字幕首尾范围内）写入 ``full_wavs_wo_gt/``，供 annotation_pipeline
       与 merged 合成 ``full_wavs/``。

    返回值：该课程下所有句子级 wav 段**最终文件路径**列表，整体按视频顺序、句内时间顺序。
    """

    course_root = course_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()

    videos = locator.list_videos(course_root)

    # 课程名从 output_root 目录名推断
    course_name = output_root.name

    # 按课时收集元信息：{课时号 -> {"课时": int, "音频": [...]}}
    lecture_meta: dict[int, dict] = {}
    all_segments: List[Path] = []
    total_time = 0.0
    audio_num = 0
    task_dir = output_root / "task"
    if task_dir.exists() and task_dir.is_dir():
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)

    def _get_wav_duration_seconds(wav_path: Path) -> float:
        with wave.open(str(wav_path), "rb") as wf:
            frame_rate = wf.getframerate()
            if frame_rate <= 0:
                return 0.0
            return round(wf.getnframes() / frame_rate, 3)

    def _extract_lecture_index(path: Path, fallback: int) -> int:
        """从路径中解析“第N讲”的 N，失败时使用 fallback。

        主要兼容 ChineseNumberedLectureLocator 产生的路径：
        .../课程名(第N讲)/video/0.mp4
        """

        pattern = re.compile(r"第(\d+)讲")
        for parent in path.parents:
            m = pattern.search(parent.name)
            if m:
                return int(m.group(1))
        return fallback

    id_cnt = 0
    for idx, video_path in enumerate(videos, start=1):
        lecture_idx = _extract_lecture_index(video_path, fallback=idx)

        # 每个原始视频一个临时子目录，用于中间文件与初始切分结果
        video_out_dir = output_root / f"video_{lecture_idx:03d}"
        try:
            seg_result = segmenter.segment_video_to_sentences(video_path, video_out_dir)
        except AudioExtractionError as exc:
            # 单个视频损坏或无法被 ffmpeg 解析时，打印错误并跳过，避免整个课程失败
            print(f"[error] 提取音频失败，跳过 {video_path}: {exc}")
            continue
        seg_paths = seg_result.paths
        seg_texts = seg_result.texts
        seg_start_times = seg_result.start_times
        auxiliary_audio_paths = seg_result.auxiliary_paths
        full_audio_paths = seg_result.full_audio_paths

        # 获取/初始化该课时的元信息结构
        lecture_entry = lecture_meta.setdefault(
            lecture_idx,
            {"课时": lecture_idx, "音频": []},
        )

        # 将切分好的音频统一重命名并移动到 output_root 下
        base_seg_idx = len(lecture_entry["音频"])
        for seg_offset, seg_path in enumerate(seg_paths):
            seg_local_idx = base_seg_idx + seg_offset + 1
            dest_name = f"wavs/{course_name}_{lecture_idx}_{seg_local_idx:04d}.wav"
            dest_path = output_root / dest_name

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                seg_path.rename(dest_path)
            except OSError:
                # 若重命名失败（例如跨设备移动），退回为 copy-then-unlink 方案
                data = seg_path.read_bytes()
                dest_path.write_bytes(data)
                seg_path.unlink(missing_ok=True)

            duration_seconds = _get_wav_duration_seconds(dest_path)
            audio_entry: dict = {
                "name": dest_name,
                # path 写为相对于仓库根目录的路径，包含 output_audio
                "path": f"{output_root.parent.name}/{output_root.name}/{dest_name}",
                "time": duration_seconds,
                "start_time": seg_start_times[seg_offset] if seg_offset < len(seg_start_times) else None,
            }
            lecture_entry["音频"].append(audio_entry)
            total_time += duration_seconds
            audio_num += 1
            transcript = ""
            if seg_offset < len(seg_texts):
                transcript = seg_texts[seg_offset]

            prediction_result: List[dict] = []
            if transcript.strip():
                prediction_result.append(
                    {
                        "value": {"text": [transcript]},
                        "from_name": "transcription",
                        "to_name": "audio",
                        "type": "textarea",
                        "origin": "prediction",
                    }
                )

            id_cnt += 1
            task_obj = {
                "id": id_cnt,
                "data": {
                    "audio": f"/label/data/local-files/?d={course_name}/{dest_name}",
                    "课时": lecture_idx,
                    "片段": seg_local_idx,
                    "time": audio_entry["time"],
                    "start_time": audio_entry["start_time"],
                },
                "predictions": [{"result": prediction_result}],
            }
            task_path = task_dir / f"{lecture_idx:02d}_{seg_local_idx:04d}.json"
            with task_path.open("w", encoding="utf-8") as f:
                json.dump(task_obj, f, ensure_ascii=False, indent=2)
            all_segments.append(dest_path)

        for aux_offset, aux_path in enumerate(auxiliary_audio_paths, start=1):
            if len(auxiliary_audio_paths) == 1:
                aux_name = f"outside_wavs/{course_name}_{lecture_idx}_outside.wav"
            else:
                aux_name = (
                    f"outside_wavs/{course_name}_{lecture_idx}_outside_{aux_offset:02d}.wav"
                )
            aux_dest_path = output_root / aux_name
            aux_dest_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                aux_path.rename(aux_dest_path)
            except OSError:
                data = aux_path.read_bytes()
                aux_dest_path.write_bytes(data)
                aux_path.unlink(missing_ok=True)
        for full_offset, full_path in enumerate(full_audio_paths, start=1):
            if len(full_audio_paths) == 1:
                full_name = f"full_wavs_wo_gt/{course_name}_{lecture_idx}_full.wav"
            else:
                full_name = (
                    f"full_wavs_wo_gt/{course_name}_{lecture_idx}_full_{full_offset:02d}.wav"
                )
            full_dest_path = output_root / full_name
            full_dest_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                full_path.rename(full_dest_path)
            except OSError:
                data = full_path.read_bytes()
                full_dest_path.write_bytes(data)
                full_path.unlink(missing_ok=True)
        if video_out_dir.exists() and video_out_dir.is_dir():
            shutil.rmtree(video_out_dir)

    # 在 output_root 下写 meta.json
    meta_path = output_root / "meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    meta_obj = {
        "课程名": course_name,
        "total_time": round(total_time, 3),
        "audio_num": audio_num,
        "课时": [lecture_meta[k] for k in sorted(lecture_meta.keys())],
    }

    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta_obj, f, ensure_ascii=False, indent=2)

    return all_segments


__all__ = ["process_course"]
