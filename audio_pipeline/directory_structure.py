from __future__ import annotations

import openpyxl

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence
import re
from datetime import datetime


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm"}


class CourseVideoLocator(ABC):
    """抽象课程目录结构。

    输入一个课程根目录，输出一个按时间/顺序排序的视频列表。
    不同课程只需要继承本类，实现自己的目录解析逻辑即可。
    """

    @abstractmethod
    def list_videos(self, course_root: Path) -> List[Path]:
        """返回该课程下所有教学视频，按时间/顺序排序。

        实现类需要保证：
        - 只返回视频文件
        - 返回的 Path 全部是绝对路径
        - 列表顺序为课程播放顺序（通常可以用文件名或时间戳排序）
        """

    def __call__(self, course_root: Path) -> List[Path]:
        return self.list_videos(course_root)


@dataclass
class LectureInfo:
    """从排课 xlsx 解析出的单节课信息，以及对应字幕文件列表。

    - course_name: 课程名称列，例如 "自然语言处理(第34讲)"
    - teacher: 教师姓名
    - start_time: 开始时间（根据 xlsx 解析为 datetime）
    - subtitles: 通过开始时间匹配到的字幕文件路径列表
    """

    course_name: str
    teacher: str
    start_time: datetime
    subtitles: List[Path]

@dataclass
class ChineseNumberedLectureLocator(CourseVideoLocator):
    """适配形如“课程名(第11讲)/video/0.mp4”目录结构的定位器。

    目录结构示例：

    course_root/
      自然语言处理 20xx-xx-xx.xlsx
      字幕文件/
        自然语言处理_王瑞_20xxxxxx_xx_xx_xx.srt
        自然语言处理_王瑞_20xxxxxx_xx_xx_xx.srt
      自然语言处理(第1讲)/
        video/0.mp4
      自然语言处理(第2讲)/
        video/0.mp4

    使用方式：
    - course_root 指向包含所有“课程名(第N讲)”子目录的目录
    - course_name 设为公共前缀，例如 "自然语言处理"
    - 会按 N 从小到大排序；每个 lecture 下的 video/*.mp4 按文件名中的数字排序
    """

    course_name: str
    video_subdir: str = "video"

    def list_videos(self, course_root: Path) -> List[Path]:
        root = course_root.expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"course_root not found: {root}")

        lecture_dirs: List[Path] = []
        index_by_dir: dict[Path, int] = {}

        pattern = re.compile(r"第(\d+)讲")

        for sub in root.iterdir():
            if not sub.is_dir():
                continue

            name = sub.name
            if not name.startswith(self.course_name):
                continue

            m = pattern.search(name)
            if not m:
                continue

            idx = int(m.group(1))
            lecture_dirs.append(sub)
            index_by_dir[sub] = idx

        # 按讲次排序
        lecture_dirs.sort(key=lambda p: index_by_dir[p])

        videos: List[Path] = []

        for lecture in lecture_dirs:
            video_dir = lecture / self.video_subdir
            if not video_dir.exists() or not video_dir.is_dir():
                continue

            # 找出 video 下名为 0.mp4 的视频文件（只处理 0.mp4）
            candidates = [
                p
                for p in video_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() in VIDEO_EXTENSIONS
                and p.name.lower() == "0.mp4"
            ]

            def sort_key(path: Path) -> tuple[int, str]:
                """优先按文件名的数字部分排序，其次按完整文件名排序。"""

                stem = path.stem
                m = re.search(r"(\d+)", stem)
                if m:
                    return int(m.group(1)), stem
                return 1_000_000_000, stem

            candidates.sort(key=sort_key)
            videos.extend(p.resolve() for p in candidates)

        return videos

    def load_lectures_from_excel(self, course_root: Path, xlsx_path: Path | None = None) -> List[LectureInfo]:
        root = course_root.expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"course_root not found: {root}")

        if xlsx_path is None:
            excel_candidates = list(root.glob("*.xlsx"))
            if not excel_candidates:
                raise FileNotFoundError(f"未在 {root} 下找到排课 xlsx 文件")
            # 若有多个，简单按文件名排序取第一个；如有需要可以显式传入 xlsx_path
            excel_candidates.sort(key=lambda p: p.name)
            xlsx_path = excel_candidates[0]
        else:
            xlsx_path = xlsx_path.expanduser().resolve()

        # 预先索引所有字幕文件：按文件名中的时间戳聚合
        subtitles_by_time: dict[datetime, List[Path]] = {}
        for srt_path in root.rglob("*.srt"):
            ts = self._parse_datetime_from_subtitle_name(srt_path.name)
            if ts is None:
                continue
            subtitles_by_time.setdefault(ts, []).append(srt_path.resolve())

        wb = openpyxl.load_workbook(str(xlsx_path), data_only=True)  # type: ignore[arg-type]
        sheet = wb.active

        # 找到表头列索引
        header_row = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True))
        header_to_index: dict[str, int] = {}
        for idx, value in enumerate(header_row):
            if isinstance(value, str):
                header_to_index[value.strip()] = idx

        try:
            idx_course = header_to_index["课程名称"]
            idx_teacher = header_to_index["教师"]
            idx_start = header_to_index["开始时间"]
        except KeyError as exc:  # noqa: BLE001
            raise KeyError("xlsx 表头需要包含：课程名称 / 教师 / 开始时间 三列") from exc

        lectures: List[LectureInfo] = []

        for row in sheet.iter_rows(min_row=2, values_only=True):
            course_name = row[idx_course]
            teacher = row[idx_teacher]
            start_val = row[idx_start]

            if course_name is None and teacher is None and start_val is None:
                continue

            if not isinstance(course_name, str):
                course_name = str(course_name) if course_name is not None else ""
            if not isinstance(teacher, str):
                teacher = str(teacher) if teacher is not None else ""

            if isinstance(start_val, datetime):
                start_time = start_val
            else:
                if start_val is None:
                    continue
                start_str = str(start_val).strip()
                # 兼容 "2025-12-30 10:50:00" 或 Excel 默认日期时间格式
                try:
                    start_time = datetime.fromisoformat(start_str)
                except ValueError:
                    # 尝试常见格式
                    try:
                        start_time = datetime.strptime(start_str, "%Y-%m-%d %H:%M:%S")
                    except ValueError:
                        continue

            subtitle_paths = subtitles_by_time.get(start_time, [])

            lectures.append(
                LectureInfo(
                    course_name=course_name,
                    teacher=teacher,
                    start_time=start_time,
                    subtitles=subtitle_paths,
                )
            )

        return lectures

    def build_lecture_subtitles(self, course_root: Path) -> dict[int, Path]:
        """为本课程构建 "第N讲 -> 字幕文件" 映射。

        约定：
        - ``course_root`` 目录结构中包含排课 xlsx 和字幕文件，
            具体规则见 ``load_lectures_from_excel`` 的文档字符串；
        - xlsx 中的 "课程名称" 列形如 ``课程名(第N讲)``，例如
            ``自然语言处理(第34讲)``；
        - 本定位器实例的 ``course_name`` 即为上述 "课程名" 部分
            （不含括号部分）。

        返回：
        - 映射 ``{课时号N: 字幕文件路径}``；若某些讲次没有匹配到字幕，
            则对应键不存在。
        """
        lectures = self.load_lectures_from_excel(course_root)
        mapping: dict[int, Path] = {}
        name_pattern = re.compile(r"(.+)\(第(\d+)讲\)")
        for lec in lectures:
                m = name_pattern.match(lec.course_name)
                if not m:
                        continue
                base_name, idx_str = m.group(1), m.group(2)
                if base_name != self.course_name:
                        continue
                if not lec.subtitles:
                        continue
                idx = int(idx_str)
                mapping.setdefault(idx, lec.subtitles[0])
        return mapping

    def _parse_datetime_from_subtitle_name(self, name: str) -> datetime | None:
        """从字幕文件名中解析时间戳。

        约定文件名形如：

            自然语言处理_王瑞_20250916_09_55_00.srt

        即包含 ``YYYYMMDD_HH_MM_SS`` 模式。
        """

        m = re.search(r"(\d{4})(\d{2})(\d{2})_(\d{2})_(\d{2})_(\d{2})", name)
        if not m:
            return None

        y, mon, d, h, mi, s = map(int, m.groups())
        try:
            return datetime(y, mon, d, h, mi, s)
        except ValueError:
            return None
