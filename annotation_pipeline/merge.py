"""
gt.json 合并工具。

两个合并类都接受 list[dict]（gt.json 解析后的列表），返回新的 list[dict]。
合并后的条目新增字段：
  - merged_count   : 合并了几个原始片段（=1 表示未合并）
  - merged_segments: 原始片段号列表
time / start_time 的计算包含片段之间的静音间隙：
  merged_time = last.start_time + last.time - first.start_time
"""

from __future__ import annotations

import math
import random
from itertools import groupby
from typing import Any

# 句末标点
_SENTENCE_FINAL = frozenset("，。！？,.!?")


# ──────────────────────────────────────────────
# 内部工具
# ──────────────────────────────────────────────

def _group_span(group: list[dict]) -> tuple[float | None, float | None]:
    """返回 (start_time, merged_duration)，包含片段间间隙。
    若字段缺失则 fallback 到各 time 之和。
    """
    if not group:
        return None, None
    first, last = group[0], group[-1]
    st = first.get("start_time")
    lt = last.get("start_time")
    ld = last.get("time")
    if st is not None and lt is not None and ld is not None:
        return st, round(lt + ld - st, 3)
    # fallback
    times = [e.get("time") for e in group]
    if any(t is None for t in times):
        return st, None
    return st, round(sum(times), 3)  # type: ignore[arg-type]


def _merge_group(group: list[dict]) -> dict:
    """将若干连续条目合并为一条。"""
    if len(group) == 1:
        result = group[0].copy()
        result["merged_count"] = 1
        result["merged_segments"] = [group[0].get("片段")]
        return result

    first = group[0]
    merged: dict[str, Any] = first.copy()
    merged["transcription"] = "".join(e.get("transcription", "") for e in group)

    start_time, duration = _group_span(group)
    if start_time is not None:
        merged["start_time"] = start_time
    if duration is not None:
        merged["time"] = duration

    merged["merged_count"] = len(group)
    merged["merged_segments"] = [e.get("片段") for e in group]
    return merged


def _sort_by_keshi_pian(entries: list[dict]) -> list[dict]:
    return sorted(entries, key=lambda e: (e.get("课时", 0), e.get("片段", 0)))


# ──────────────────────────────────────────────
# Merger 1：按句末标点合并
# ──────────────────────────────────────────────

class PunctuationMerger:
    """若某条目的 transcription 末字符不是句末标点（，。！？,.!?），
    则将它与同一课时的下一片段合并，直到遇到句末标点为止。

    合并后 time 覆盖首片段起始到末片段结束，包含中间静音。
    """

    _BAD_TRANSCRIPTIONS = {"", "error"}

    def merge(self, entries: list[dict]) -> list[dict]:
        sorted_entries = _sort_by_keshi_pian(entries)
        result: list[dict] = []

        for _keshi, group_iter in groupby(sorted_entries, key=lambda e: e.get("课时")):
            pending: list[dict] = []
            for entry in group_iter:
                text = entry.get("transcription", "")
                if text in self._BAD_TRANSCRIPTIONS:
                    continue
                pending.append(entry)
                # 遇到句末标点则将 pending 整组输出
                if text and text[-1] in _SENTENCE_FINAL:
                    result.append(_merge_group(pending))
                    pending = []
            # 末尾未以标点结束的剩余片段
            if pending:
                result.append(_merge_group(pending))

        return result


# ──────────────────────────────────────────────
# Merger 2：按时长均匀化合并
# 时长分布（仅区间内）:
#   [  1.0,  3.0) █████████████████              147
#   [  3.0,  5.0) █████████████████████████████  246
#   [  5.0,  7.0) █████████████████████████████  248
#   [  7.0,  9.0) ██████████████████████████████ 258
#   [  9.0, 11.0) ████████████████████████       209
#   [ 11.0, 13.0) █████████████████████████      218
#   [ 13.0, 15.0) █████████████████████          183
# ──────────────────────────────────────────────

class DurationMerger:
    """将同一课时内连续片段合并，使输出时长近似均匀分布在 [min_s, max_s]。

    策略：
    - 每组开始时从 Uniform(min_s, max_s) 随机抽一个目标时长 target。
    - 累积片段，直到当前组时长 >= target 或再加下一片段会超过 max_s 时输出。
    - 若当前组时长 < min_s，宁可略超 target/max_s 也继续并入。
    - 单个片段本身超过 max_s 的，单独保留，不强制拆分。
    """

    def __init__(self, min_s: float = 1.0, max_s: float = 15.0,
                 n_bins: int = 7, seed: int | None = None):
        self.min_s = min_s
        self.max_s = max_s
        self.n_bins = n_bins
        self._rng = random.Random(seed)

    def _pending_duration(self, pending: list[dict], next_entry: dict | None = None) -> float:
        """计算 pending（含 next_entry 可选）的真实时长（含间隙）。"""
        group = pending if next_entry is None else pending + [next_entry]
        _, dur = _group_span(group)
        if dur is not None:
            return dur
        return sum(e.get("time", 0.0) or 0.0 for e in group)

    def _next_target(self) -> float:
        return self._rng.uniform(self.min_s, self.max_s)

    def merge(self, entries: list[dict]) -> list[dict]:
        sorted_entries = _sort_by_keshi_pian(entries)
        result: list[dict] = []

        for _keshi, group_iter in groupby(sorted_entries, key=lambda e: e.get("课时")):
            pending: list[dict] = []
            target = self._next_target()

            for entry in group_iter:
                entry_dur = entry.get("time", 0.0) or 0.0

                # 单个片段本身超过 max_s：先输出 pending，再单独保留
                if entry_dur > self.max_s:
                    if pending:
                        result.append(_merge_group(pending))
                        pending = []
                        target = self._next_target()
                    result.append(_merge_group([entry]))
                    continue

                if not pending:
                    pending.append(entry)
                    continue

                pending_dur = self._pending_duration(pending)
                candidate_dur = self._pending_duration(pending, entry)

                # 当前组太短，必须继续并入
                if pending_dur < self.min_s:
                    pending.append(entry)
                    continue

                # 硬上限：加入后必然超过 max_s，直接输出
                if candidate_dur > self.max_s:
                    result.append(_merge_group(pending))
                    pending = [entry]
                    target = self._next_target()
                    continue

                # 就近原则：选择加入前/后哪个更接近 target
                if abs(candidate_dur - target) < abs(pending_dur - target):
                    pending.append(entry)
                else:
                    result.append(_merge_group(pending))
                    pending = [entry]
                    target = self._next_target()

            if pending:
                result.append(_merge_group(pending))

        # 按课时重排片段号（从 1 开始），清空 audio
        pian_counter: dict[Any, int] = {}
        for entry in result:
            k = entry.get("课时")
            pian_counter[k] = pian_counter.get(k, 0) + 1
            entry["片段"] = pian_counter[k]
            entry["audio"] = ""

        print(self.stats(result))
        return result

    def stats(self, merged: list[dict]) -> str:
        """返回合并结果的时长分布统计字符串。"""
        times = [e.get("time") for e in merged]
        valid = [t for t in times if t is not None]
        if not valid:
            return "(无时长数据)"

        total = len(valid)
        below = sum(1 for t in valid if t < self.min_s)
        above = sum(1 for t in valid if t > self.max_s)
        in_range = total - below - above

        mean = sum(valid) / total
        variance = sum((t - mean) ** 2 for t in valid) / total
        std = math.sqrt(variance)
        total_s = sum(valid)

        # 等宽分箱（覆盖 [min_s, max_s]）
        bin_w = (self.max_s - self.min_s) / self.n_bins
        bins: list[int] = [0] * self.n_bins
        for t in valid:
            if self.min_s <= t <= self.max_s:
                idx = min(int((t - self.min_s) / bin_w), self.n_bins - 1)
                bins[idx] += 1

        bar_max = max(bins) if bins else 1
        bar_width = 30

        lines = [
            f"合并后共 {total} 条  总时长 {total_s / 60:.1f} min",
            f"均值 {mean:.2f}s  标准差 {std:.2f}s  "
            f"< {self.min_s}s: {below}  [{self.min_s},{self.max_s}]s: {in_range}  > {self.max_s}s: {above}",
            "",
            "时长分布（仅区间内）:",
        ]
        for i, count in enumerate(bins):
            lo = self.min_s + i * bin_w
            hi = lo + bin_w
            bar = "█" * round(count / bar_max * bar_width) if bar_max else ""
            lines.append(f"  [{lo:5.1f},{hi:5.1f}) {bar:<{bar_width}} {count}")

        return "\n".join(lines)
