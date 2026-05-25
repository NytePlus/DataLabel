from __future__ import annotations

import re
import math
import subprocess
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

from array import array
import wave


DEFAULT_SAMPLE_RATE = 16000
DEFAULT_FRAME_MS = 30  # 默认按 30ms 一帧


class AudioExtractionError(RuntimeError):
    pass


def run_ffmpeg_extract_wav(
    video_path: Path,
    wav_path: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> None:
    """调用 ffmpeg 从视频中抽取单声道 16kHz wav。

    依赖本机安装 ffmpeg 命令行工具。
    """

    video_path = video_path.expanduser().resolve()
    wav_path = wav_path.expanduser().resolve()
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",  # 覆盖输出
        "-i",
        str(video_path),
        "-ac",
        "1",  # 单声道
        "-ar",
        str(sample_rate),
        "-vn",  # 去掉视频流
        "-f",
        "wav",
        str(wav_path),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AudioExtractionError(
            f"ffmpeg failed for {video_path}: {proc.stderr.strip()}"
        )


@dataclass
class SegmentResult:
    """``segment_video_to_sentences`` 的完整返回值。"""

    paths: List[Path]            # 句子级 wav 段路径（按时间顺序）
    start_times: List[float]     # 各片段在 full_wav 中的起始时间（秒）
    texts: List[str]             # 各片段对应的字幕/转录文本（可为空列表）
    auxiliary_paths: List[Path]  # 字幕覆盖范围之外的合并音频（如有）
    full_audio_paths: List[Path] # 完整讲段音频（如有，从首段开始到末段结束）


@dataclass
class AudioSegmenter(ABC):
    """音频分段器基类。

    约定通用接口：
    - ``segment_video_to_sentences``：视频 -> ``SegmentResult``
    - ``segment_wav_to_sentences``：单个 wav -> (片段路径列表, 起始时间列表)

    具体分段策略由子类实现，例如：
    - VadSegmenter：基于能量阈值的简单 VAD
    - SubtitlesSegmenter：根据字幕时间轴进行切分
    """

    sample_rate: int = DEFAULT_SAMPLE_RATE

    def extract_audio(self, video_path: Path, wav_path: Path) -> Path:
        run_ffmpeg_extract_wav(video_path, wav_path, self.sample_rate)
        return wav_path

    @abstractmethod
    def segment_wav_to_sentences(
        self, wav_path: Path, out_dir: Path
    ) -> Tuple[List[Path], List[float]]:
        """将一个 wav 切成若干"句子"段。

        返回 ``(片段路径列表, 各片段在该 wav 中的起始时间列表)``。
        子类需要实现具体切分逻辑。
        """

    def segment_video_to_sentences(
        self, video_path: Path, out_dir: Path
    ) -> SegmentResult:
        """默认一站式流程：视频 -> 抽取整段音频 -> 句子级 wav 段。"""

        video_path = video_path.expanduser().resolve()
        out_dir = out_dir.expanduser().resolve()

        stem = video_path.stem
        tmp_wav = out_dir / f"{stem}_full.wav"

        self.extract_audio(video_path, tmp_wav)
        segments_dir = out_dir / stem
        paths, start_times = self.segment_wav_to_sentences(tmp_wav, segments_dir)
        return SegmentResult(
            paths=paths,
            start_times=start_times,
            texts=[],
            auxiliary_paths=[],
            full_audio_paths=[],
        )


class VadSegmenter(AudioSegmenter):
    """基于能量阈值的语音分段器实现。"""

    frame_ms: int = DEFAULT_FRAME_MS
    max_segment_seconds: float = 10.0
    # 希望每一段尽量在 1~10 秒之间
    min_speech_seconds: float = 1.0  # 小于这个长度的段会被丢弃
    silence_threshold_ms: int = 1000  # 视为"句间停顿"的最小静音时长
    energy_threshold_ratio: float = 1.5  # 相对平均能量的阈值系数
    energy_floor: float = 1_000.0  # 绝对能量下限，避免全静音时误检

    # --- VAD 主流程 -----------------------------------------------------

    def _read_wav(self, wav_path: Path) -> Tuple[bytes, int]:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                raise AudioExtractionError(
                    f"{wav_path} 必须是 16-bit 单声道 wav，可通过 extract_audio 预处理"
                )
            sample_rate = wf.getframerate()
            if sample_rate != self.sample_rate:
                raise AudioExtractionError(
                    f"{wav_path} 采样率为 {sample_rate}, 期望 {self.sample_rate}"
                )
            pcm_data = wf.readframes(wf.getnframes())
        return pcm_data, sample_rate

    def _frame_generator(self, pcm_data: bytes) -> Iterable[bytes]:
        bytes_per_sample = 2  # 16-bit
        frame_size = int(self.sample_rate * self.frame_ms / 1000) * bytes_per_sample
        for start in range(0, len(pcm_data), frame_size):
            end = start + frame_size
            if end > len(pcm_data):
                break
            yield pcm_data[start:end]

    def _detect_speech_frames(self, pcm_data: bytes) -> List[bool]:
        energies: List[float] = []
        for frame in self._frame_generator(pcm_data):
            samples = array("h")
            samples.frombytes(frame)
            if not samples:
                energies.append(0.0)
                continue
            # 简单能量：平均平方幅度
            energy = sum(s * s for s in samples) / len(samples)
            energies.append(float(energy))

        if not energies:
            return []

        mean_energy = sum(energies) / len(energies)
        threshold = max(self.energy_floor, mean_energy * self.energy_threshold_ratio)

        flags: List[bool] = [e >= threshold for e in energies]

        # 简单平滑：
        # - 内部很短的静音（例如 < 300ms）视为语音的一部分，避免一句话被切碎
        # - 很短的"语音冒头"去掉，避免产生很多零碎小段
        frame_duration = self.frame_ms / 1000.0
        max_silence_inside_speech_s = 0.3
        max_noise_speech_s = 0.2
        max_silence_frames = int(max_silence_inside_speech_s / frame_duration)
        max_noise_speech_frames = int(max_noise_speech_s / frame_duration)

        # 1) 将语音段内部的短静音补成语音
        i = 0
        n = len(flags)
        while i < n:
            if flags[i]:
                i += 1
                continue
            # 找到一段连续的静音 [i, j)
            j = i
            while j < n and not flags[j]:
                j += 1
            # 查看两侧是否都是语音，且静音段不长，则视为语音内部停顿
            if (
                j - i <= max_silence_frames
                and i > 0
                and j < n
                and flags[i - 1]
                and flags[j]
            ):
                for k in range(i, j):
                    flags[k] = True
            i = j

        # 2) 去掉很短的"假语音"岛
        i = 0
        while i < n:
            if not flags[i]:
                i += 1
                continue
            # 连续语音段 [i, j)
            j = i
            while j < n and flags[j]:
                j += 1
            if j - i <= max_noise_speech_frames:
                for k in range(i, j):
                    flags[k] = False
            i = j

        return flags

    def _merge_frames_to_segments(self, flags: List[bool]) -> List[Tuple[int, int]]:
        if not flags:
            return []

        frame_duration = self.frame_ms / 1000.0
        silence_frames_threshold = int(self.silence_threshold_ms / self.frame_ms)

        segments: List[Tuple[int, int]] = []
        start_idx: int | None = None
        silence_count = 0

        for i, is_speech in enumerate(flags):
            if is_speech:
                if start_idx is None:
                    start_idx = i
                silence_count = 0
            else:
                if start_idx is not None:
                    silence_count += 1
                    if silence_count >= silence_frames_threshold:
                        end_idx = i - silence_count + 1
                        if end_idx > start_idx:
                            segments.append((start_idx, end_idx))
                        start_idx = None
                        silence_count = 0

        # 结尾尾巴
        if start_idx is not None:
            segments.append((start_idx, len(flags)))

        # 丢弃过短段
        min_frames = int(self.min_speech_seconds / frame_duration)
        segments = [seg for seg in segments if seg[1] - seg[0] >= min_frames]

        # 按最大时长再切块
        max_frames = int(self.max_segment_seconds / frame_duration)
        chopped: List[Tuple[int, int]] = []
        for start, end in segments:
            length = end - start
            if length <= max_frames:
                chopped.append((start, end))
                continue
            # 超长段按 max_frames 切
            num_chunks = math.ceil(length / max_frames)
            for k in range(num_chunks):
                cs = start + k * max_frames
                ce = min(start + (k + 1) * max_frames, end)
                if ce - cs >= min_frames:
                    chopped.append((cs, ce))

        return chopped

    def _write_segment_wav(
        self,
        pcm_data: bytes,
        segment: Tuple[int, int],
        out_path: Path,
    ) -> None:
        bytes_per_sample = 2
        frame_size = int(self.sample_rate * self.frame_ms / 1000) * bytes_per_sample
        start_frame, end_frame = segment
        start_byte = start_frame * frame_size
        end_byte = end_frame * frame_size
        segment_bytes = pcm_data[start_byte:end_byte]

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(bytes_per_sample)
            wf.setframerate(self.sample_rate)
            wf.writeframes(segment_bytes)

    # --- 对外主接口 -----------------------------------------------------

    def segment_wav_to_sentences(
        self, wav_path: Path, out_dir: Path
    ) -> Tuple[List[Path], List[float]]:
        """将一个 wav 切成若干"句子"段，每段不超过 max_segment_seconds。

        返回 ``(片段路径列表, 各片段在 wav 中的起始时间列表)``。
        """

        wav_path = wav_path.expanduser().resolve()
        out_dir = out_dir.expanduser().resolve()

        pcm_data, _ = self._read_wav(wav_path)
        flags = self._detect_speech_frames(pcm_data)
        segments = self._merge_frames_to_segments(flags)

        frame_duration = self.frame_ms / 1000.0
        out_paths: List[Path] = []
        start_times: List[float] = []
        for idx, seg in enumerate(segments, start=1):
            start_times.append(round(seg[0] * frame_duration, 3))
            out_path = out_dir / f"seg_{idx:04d}.wav"
            self._write_segment_wav(pcm_data, seg, out_path)
            out_paths.append(out_path)

        return out_paths, start_times


@dataclass
class SubtitleEntry:
    start_t: float
    end_t: float
    text: str


@dataclass
class SubtitleSegment:
    start_t: float
    end_t: float
    text: str


class SubtitlesSegmenter(AudioSegmenter):
    """根据字幕文件进行切分的分段器。

    当前实现假定：
    - 通过 ``lecture_subtitles`` 提前建立好 "第N讲 -> 字幕文件路径" 的映射
    - 视频路径中包含 "第N讲" 字样（与 ChineseNumberedLectureLocator 一致）
    """

    # "第N讲" -> 字幕文件路径
    lecture_subtitles: dict[int, Path]
    min_time: float
    max_time: float | None
    skip_initial_seconds: float

    def __init__(
        self,
        lecture_subtitles: dict[int, Path],
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        min_time: float = 0.0,
        max_time: float | None = None,
        skip_initial_seconds: float = 335.0,
    ) -> None:
        super().__init__(sample_rate=sample_rate)
        self.lecture_subtitles = lecture_subtitles
        if min_time < 0:
            raise ValueError("min_time 必须大于等于 0")
        if max_time is not None and max_time <= 0:
            raise ValueError("max_time 必须大于 0")
        self.min_time = min_time
        self.max_time = max_time
        self.skip_initial_seconds = skip_initial_seconds

    def _extract_lecture_index(self, video_path: Path) -> int | None:
        pattern = re.compile(r"第(\d+)讲")
        for parent in video_path.parents:
            m = pattern.search(parent.name)
            if m:
                return int(m.group(1))
        return None

    def _parse_timecode(self, s: str) -> float:
        """将 "HH:MM:SS,mmm" 解析为秒。"""

        hms, ms = s.split(",")
        h, m, sec = hms.split(":")
        return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000.0

    def _parse_srt_segments(self, srt_path: Path) -> List[SubtitleEntry]:
        text = srt_path.read_text(encoding="utf-8")
        segments: List[SubtitleEntry] = []

        for block in re.split(r"\n\s*\n", text):
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            if not lines:
                continue
            time_idx = next((idx for idx, line in enumerate(lines) if "-->" in line), None)
            if time_idx is None:
                continue

            parts = lines[time_idx].split("-->")
            if len(parts) != 2:
                continue
            start_str = parts[0].strip()
            end_str = parts[1].strip().split()[0]
            try:
                start_t = self._parse_timecode(start_str)
                end_t = self._parse_timecode(end_str)
            except Exception:  # noqa: BLE001 - 容错处理，跳过异常时间行
                continue
            if end_t <= self.skip_initial_seconds:
                continue
            start_t = max(start_t, self.skip_initial_seconds)
            if end_t > start_t:
                segments.append(
                    SubtitleEntry(
                        start_t=start_t,
                        end_t=end_t,
                        text="\n".join(lines[time_idx + 1 :]).strip(),
                    )
                )

        return segments

    def _merge_short_segments(
        self, segments: List[SubtitleEntry]
    ) -> List[SubtitleSegment]:
        if not segments:
            return []
        if self.min_time <= 0:
            for segment in segments:
                seg_duration = segment.end_t - segment.start_t
                if self.max_time is not None and seg_duration > self.max_time:
                    print(f"字幕段 {segment.end_t - segment.start_t:.3f}s 自身已超过 max_time={self.max_time:.3f}s")
            return [
                SubtitleSegment(
                    start_t=segment.start_t,
                    end_t=segment.end_t,
                    text=segment.text,
                )
                for segment in segments
            ]

        merged: List[SubtitleSegment] = []
        current_start: float | None = None
        current_end: float | None = None
        current_speech_duration = 0.0
        current_texts: List[str] = []

        for segment in segments:
            seg_duration = segment.end_t - segment.start_t
            if self.max_time is not None and seg_duration > self.max_time:
                warnings.warn(
                    f"字幕段 {segment.end_t - segment.start_t:.3f}s 自身{seg_duration:.3f}s已超过 max_time={self.max_time:.3f}s",
                    stacklevel=2,
                )

            if current_start is None:
                current_start = segment.start_t
                current_end = segment.end_t
                current_speech_duration = seg_duration
                current_texts = [segment.text] if segment.text else []
            else:
                candidate_span = segment.end_t - current_start
                if self.max_time is not None and candidate_span > self.max_time:
                    merged.append(
                        SubtitleSegment(
                            start_t=current_start,
                            end_t=current_end,
                            text="\n".join(current_texts).strip(),
                        )
                    )
                    current_start = segment.start_t
                    current_end = segment.end_t
                    current_speech_duration = seg_duration
                    current_texts = [segment.text] if segment.text else []
                else:
                    current_end = segment.end_t
                    current_speech_duration += seg_duration
                    if segment.text:
                        current_texts.append(segment.text)

            if current_speech_duration >= self.min_time:
                merged.append(
                    SubtitleSegment(
                        start_t=current_start,
                        end_t=current_end,
                        text="\n".join(current_texts).strip(),
                    )
                )
                current_start = None
                current_end = None
                current_speech_duration = 0.0
                current_texts = []

        if current_start is not None and current_end is not None:
            if merged:
                prev_segment = merged[-1]
                can_merge_tail = (
                    self.max_time is None
                    or (current_end - prev_segment.start_t) <= self.max_time
                )
                if can_merge_tail:
                    merged[-1] = SubtitleSegment(
                        start_t=prev_segment.start_t,
                        end_t=current_end,
                        text="\n".join(
                            [part for part in [prev_segment.text, *current_texts] if part]
                        ).strip(),
                    )
                else:
                    merged.append(
                        SubtitleSegment(
                            start_t=current_start,
                            end_t=current_end,
                            text="\n".join(current_texts).strip(),
                        )
                    )
            else:
                merged.append(
                    SubtitleSegment(
                        start_t=current_start,
                        end_t=current_end,
                        text="\n".join(current_texts).strip(),
                    )
                )

        return merged

    def _read_wav(self, wav_path: Path) -> Tuple[bytes, int]:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                raise AudioExtractionError(
                    f"{wav_path} 必须是 16-bit 单声道 wav，可通过 extract_audio 预处理"
                )
            sample_rate = wf.getframerate()
            if sample_rate != self.sample_rate:
                raise AudioExtractionError(
                    f"{wav_path} 采样率为 {sample_rate}, 期望 {self.sample_rate}"
                )
            pcm_data = wf.readframes(wf.getnframes())
        return pcm_data, sample_rate

    def _write_segment_by_time(
        self,
        pcm_data: bytes,
        start_t: float,
        end_t: float,
        out_path: Path,
    ) -> None:
        bytes_per_sample = 2
        start_sample = int(start_t * self.sample_rate)
        end_sample = int(end_t * self.sample_rate)
        start_byte = start_sample * bytes_per_sample
        end_byte = end_sample * bytes_per_sample
        segment_bytes = pcm_data[start_byte:end_byte]

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(bytes_per_sample)
            wf.setframerate(self.sample_rate)
            wf.writeframes(segment_bytes)

    def _write_merged_complement_segments(
        self,
        pcm_data: bytes,
        total_duration: float,
        segments: List[SubtitleSegment],
        out_path: Path,
    ) -> Path | None:
        bytes_per_sample = 2
        merged_bytes = bytearray()
        last_end_t = 0.0

        for segment in segments:
            gap_start_t = max(0.0, last_end_t)
            gap_end_t = min(total_duration, segment.start_t)
            if gap_end_t > gap_start_t:
                start_sample = int(gap_start_t * self.sample_rate)
                end_sample = int(gap_end_t * self.sample_rate)
                merged_bytes.extend(
                    pcm_data[start_sample * bytes_per_sample : end_sample * bytes_per_sample]
                )
            last_end_t = max(last_end_t, segment.end_t)

        tail_start_t = max(0.0, last_end_t)
        tail_end_t = max(tail_start_t, total_duration)
        if tail_end_t > tail_start_t:
            start_sample = int(tail_start_t * self.sample_rate)
            end_sample = int(tail_end_t * self.sample_rate)
            merged_bytes.extend(
                pcm_data[start_sample * bytes_per_sample : end_sample * bytes_per_sample]
            )

        if not merged_bytes:
            return None

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(bytes_per_sample)
            wf.setframerate(self.sample_rate)
            wf.writeframes(bytes(merged_bytes))
        return out_path

    def segment_wav_to_sentences(
        self, wav_path: Path, out_dir: Path
    ) -> Tuple[List[Path], List[float]]:
        """本类主要通过 ``segment_video_to_sentences`` 使用。

        直接对孤立的 wav 使用字幕切分时，需要自行约定字幕文件位置，
        这里暂不提供默认实现。
        """

        raise NotImplementedError(
            "SubtitlesSegmenter 需要结合视频路径和课时索引来定位字幕文件，"
            "请使用 segment_video_to_sentences。",
        )

    def segment_video_to_sentences(
        self, video_path: Path, out_dir: Path
    ) -> SegmentResult:
        """视频 -> 抽取整段音频 -> 按字幕时间轴切分。"""

        video_path = video_path.expanduser().resolve()
        out_dir = out_dir.expanduser().resolve()

        lecture_idx = self._extract_lecture_index(video_path)
        if lecture_idx is None:
            raise AudioExtractionError(f"无法从路径推断课时编号: {video_path}")

        srt_path = self.lecture_subtitles.get(lecture_idx)
        if srt_path is None:
            raise AudioExtractionError(f"找不到对应课时的字幕文件: 第{lecture_idx}讲")

        stem = video_path.stem
        tmp_wav = out_dir / f"{stem}_full.wav"

        self.extract_audio(video_path, tmp_wav)

        segments_dir = out_dir / stem
        segments_dir.mkdir(parents=True, exist_ok=True)

        pcm_data, _ = self._read_wav(tmp_wav)
        time_segments = self._merge_short_segments(self._parse_srt_segments(srt_path))
        texts = [segment.text for segment in time_segments]
        total_duration = len(pcm_data) / (2 * self.sample_rate)

        # full_from_skip.wav：从第一个字幕片段起点到最后一个字幕片段终点
        full_audio_paths: List[Path] = []
        full_start_t = min(s.start_t for s in time_segments)
        full_end_t = max(s.end_t for s in time_segments)
        full_start_t = min(max(full_start_t, 0.0), total_duration)
        full_end_t = min(max(full_end_t, full_start_t), total_duration)
        if full_end_t > full_start_t:
            full_out_path = segments_dir / "full_from_skip.wav"
            self._write_segment_by_time(
                pcm_data, full_start_t, full_end_t, full_out_path
            )
            full_audio_paths = [full_out_path]

        # start_time = 各片段在 full_from_skip.wav 中的偏移
        start_times = [
            round(max(0.0, segment.start_t - full_start_t), 3)
            for segment in time_segments
        ]

        out_paths: List[Path] = []
        for idx, segment in enumerate(time_segments, start=1):
            out_path = segments_dir / f"seg_{idx:04d}.wav"
            self._write_segment_by_time(
                pcm_data, segment.start_t, segment.end_t, out_path
            )
            out_paths.append(out_path)

        outside_path = self._write_merged_complement_segments(
            pcm_data=pcm_data,
            total_duration=total_duration,
            segments=time_segments,
            out_path=segments_dir / "outside_segments_merged.wav",
        )
        auxiliary_paths = [outside_path] if outside_path is not None else []

        return SegmentResult(
            paths=out_paths,
            start_times=start_times,
            texts=texts,
            auxiliary_paths=auxiliary_paths,
            full_audio_paths=full_audio_paths,
        )
