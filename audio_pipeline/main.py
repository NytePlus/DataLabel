from __future__ import annotations

import re
from pathlib import Path

from audio_pipeline.directory_structure import ChineseNumberedLectureLocator
from audio_pipeline.audio_segment import SubtitlesSegmenter
from audio_pipeline.pipeline import process_course


RAW_ROOT = Path("class_raw")
OUTPUT_BASE = Path("output_audio")

# 课程目录名形如：  自然语言处理(第11讲)
COURSE_DIR_PATTERN = re.compile(r"(.+)\(第(\d+)讲\)")


def discover_courses(raw_root: Path) -> set[str]:
    """在 class_raw 下自动发现所有课程名。

    约定（实际目录结构）：
    - raw_root 下的每个子目录是一个课程目录，例如 "自然语言处理/"
    - 课程目录内部包含若干形如 "课程名(第N讲)" 的子目录
    - "课程名" 可以包含中文和空格，N 为整数

    返回所有去重后的课程名集合。
    """

    raw_root = raw_root.expanduser().resolve()
    if not raw_root.exists():
        raise FileNotFoundError(f"raw_root not found: {raw_root}")

    course_names: set[str] = set()
    for course_dir in raw_root.iterdir():
        if not course_dir.is_dir():
            continue

        # 在课程目录内部查找形如 "课程名(第N讲)" 的子目录
        for child in course_dir.iterdir():
            if not child.is_dir():
                continue
            m = COURSE_DIR_PATTERN.match(child.name)
            if not m:
                continue
            course_name = m.group(1)
            course_names.add(course_name)
            # 同一课程目录下只需找到一个讲次即可确认课程名
            break

    return course_names


if __name__ == "__main__":  
    raw_root = RAW_ROOT
    output_base = OUTPUT_BASE

    course_names = discover_courses(raw_root)
    if not course_names:
        print(f"[info] 在 {raw_root.resolve()} 下没有发现任何课程目录")
        exit(0)

    print(f"[info] 共发现 {len(course_names)} 门课程：")
    for name in sorted(course_names):
        print(f"  - {name}")

    for course_name in sorted(course_names):
        course_root = raw_root / course_name
        output_root = output_base / course_name
        meta_path = output_root / "meta.json"

        if meta_path.exists():
            print(f"[skip] 课程已处理，跳过：{course_name} ({meta_path})")
            continue

        print(f"[run ] 开始处理课程：{course_name}")
        locator = ChineseNumberedLectureLocator(course_name=course_name)

        lecture_subtitles = locator.build_lecture_subtitles(course_root)

        segmenter = SubtitlesSegmenter(
            lecture_subtitles=lecture_subtitles, 
            min_time=0.0, 
            max_time=10.0
        )

        segments = process_course(
            course_root=course_root,
            output_root=output_root,
            locator=locator,
            segmenter=segmenter,
        )

        print(f"[done] 课程 {course_name} 处理完成，共生成 {len(segments)} 段音频")
