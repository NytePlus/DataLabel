#!/usr/bin/env python3
"""
用 task 目录中的字段 patch 一个 gt.json 文件。

对应关系：gt 条目的 (课时, 片段) == task JSON 的 data.(课时, 片段)
将 task JSON data 中有而 gt 条目中没有的字段追加进去。

用法：
    python3 scripts/patch_gt_from_task.py \\
        --task  output_audio/自然语言处理/task \\
        --gt    gt26-04-19.json \\
        --out   gt26-04-19-patched.json
"""

import argparse
import json
from pathlib import Path


def load_task_index(task_dir: Path) -> dict[tuple[int, int], dict]:
    """返回 {(课时, 片段): data_dict} 索引。"""
    index: dict[tuple[int, int], dict] = {}
    for path in task_dir.glob("*.json"):
        with path.open(encoding="utf-8") as f:
            obj = json.load(f)
        data = obj.get("data", {})
        key = (data.get("课时"), data.get("片段"))
        if None not in key:
            index[key] = data
    return index


def patch(task_dir: Path, gt_path: Path, out_path: Path) -> None:
    print(f"加载 task 索引: {task_dir}")
    task_index = load_task_index(task_dir)
    print(f"  {len(task_index)} 条 task 记录")

    print(f"加载 gt: {gt_path}")
    with gt_path.open(encoding="utf-8") as f:
        gt: list[dict] = json.load(f)
    print(f"  {len(gt)} 条 gt 记录")

    patched = 0
    skipped = 0
    for entry in gt:
        key = (entry.get("课时"), entry.get("片段"))
        task_data = task_index.get(key)
        if task_data is None:
            skipped += 1
            continue
        # 只写入 gt 中尚不存在的字段（排除 audio/课时/片段 本身）
        skip_keys = {"audio", "课时", "片段"}
        new_fields = {k: v for k, v in task_data.items()
                      if k not in skip_keys and k not in entry}
        if new_fields:
            entry.update(new_fields)
            patched += 1

    print(f"patch 完成: {patched} 条更新，{skipped} 条在 task 中找不到对应")

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(gt, f, ensure_ascii=False, indent=2)
    print(f"已写出: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="用 task 目录字段 patch gt.json")
    parser.add_argument("--task", required=True, type=Path, help="task 目录路径")
    parser.add_argument("--gt",   required=True, type=Path, help="原始 gt.json 路径")
    parser.add_argument("--out",  required=True, type=Path, help="输出 json 路径")
    args = parser.parse_args()

    patch(args.task, args.gt, args.out)


if __name__ == "__main__":
    main()
