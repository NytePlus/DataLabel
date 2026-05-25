#!/usr/bin/env python3
"""
将 merged / merged_v1 中的 start_time 从 full_wavs_wo_gt 时间轴改为 full_wavs 时间轴。

与 annotation_pipeline.extract_wavs._synthesize_full_wavs_from_merged 一致：
按「课时」分组，t0 = 该组内所有条目的 min(start_time)，每条执行
    start_time <- round(start_time - t0, 3)
并写入 full_wavs_wo_gt_t0 = t0（供 scripts/patch_slide.py 等还原 wo_gt 坐标）。

用法示例：
    python3 scripts/patch_start_time.py --dry-run
    python3 scripts/patch_start_time.py --backup
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MERGED = (
    REPO_ROOT
    / "output_audio"
    / "自然语言处理"
    / "final_results_v1"
    / "merged.json"
)
DEFAULT_MERGED_V1 = (
    REPO_ROOT
    / "output_audio"
    / "自然语言处理"
    / "final_results_v1"
    / "merged_v1.json"
)


def _require_number(value: Any, field: str, ctx: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{ctx}: {field!r} must be a number, got {type(value).__name__}")
    return float(value)


def lesson_t0(entries: list[dict], ctx: str) -> float:
    starts: list[float] = []
    for i, e in enumerate(entries):
        if "start_time" not in e:
            raise ValueError(f"{ctx}: entry index {i} missing start_time")
        starts.append(_require_number(e["start_time"], "start_time", ctx))
    if not starts:
        raise ValueError(f"{ctx}: empty lesson group")
    return round(min(starts), 3)


def patch_entries(entries: list[dict], *, ctx: str) -> dict[int, float]:
    """Mutates entries in place. Returns 课时 -> t0 map."""
    groups: dict[int, list[dict]] = defaultdict(list)
    order: list[int] = []
    for e in entries:
        if "课时" not in e:
            raise ValueError(f"{ctx}: entry missing 课时: {e.get('id')!r}")
        k = e["课时"]
        if not isinstance(k, int):
            raise ValueError(f"{ctx}: 课时 must be int, got {k!r}")
        if k not in groups:
            order.append(k)
        groups[k].append(e)

    t0_map: dict[int, float] = {}
    for k in order:
        group = groups[k]
        t0 = lesson_t0(group, f"{ctx} 课时={k}")
        t0_map[k] = t0
        for e in group:
            st = _require_number(e["start_time"], "start_time", f"{ctx} id={e.get('id')}")
            e["start_time"] = round(st - t0, 3)
        for e in group:
            e["full_wavs_wo_gt_t0"] = t0
    return t0_map


def maybe_backup(path: Path) -> None:
    bak = path.with_suffix(path.suffix + ".bak")
    shutil.copy2(path, bak)
    print(f"[info] backup: {bak}")


def process_file(path: Path, *, dry_run: bool, backup: bool) -> None:
    try:
        ctx = str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        ctx = str(path.resolve())
    with path.open(encoding="utf-8") as f:
        entries = json.load(f)
    if not isinstance(entries, list):
        raise ValueError(f"{ctx}: root JSON must be a list")

    groups_preview: dict[int, list[dict]] = defaultdict(list)
    for e in entries:
        if "课时" not in e or "start_time" not in e:
            continue
        groups_preview[int(e["课时"])].append(e)

    preview_t0: dict[int, float] = {}
    for k, g in sorted(groups_preview.items()):
        preview_t0[k] = lesson_t0(g, f"{ctx} 课时={k}")

    print(f"[plan] {ctx}: {len(entries)} entries, {len(preview_t0)} lessons")
    for k in sorted(preview_t0.keys()):
        print(f"  课时 {k}: full_wavs_wo_gt_t0 = {preview_t0[k]:.3f}s")

    if dry_run:
        return

    if backup:
        maybe_backup(path)

    patch_entries(entries, ctx=ctx)

    with path.open("w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[ok] wrote {path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Patch start_time from wo_gt frame to full_wavs frame.")
    p.add_argument(
        "--merged",
        type=Path,
        default=DEFAULT_MERGED,
        help=f"path to merged.json (default: {DEFAULT_MERGED})",
    )
    p.add_argument(
        "--merged-v1",
        type=Path,
        default=DEFAULT_MERGED_V1,
        help=f"path to merged_v1.json (default: {DEFAULT_MERGED_V1})",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="only print per-lesson t0; do not modify files",
    )
    p.add_argument(
        "--backup",
        action="store_true",
        help="before writing, copy each target to same name with .bak suffix",
    )
    args = p.parse_args()

    for path in (args.merged.resolve(), args.merged_v1.resolve()):
        if not path.is_file():
            raise FileNotFoundError(path)
        process_file(path, dry_run=args.dry_run, backup=args.backup)


if __name__ == "__main__":
    main()
