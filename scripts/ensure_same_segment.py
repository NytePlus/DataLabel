#!/usr/bin/env python3
"""
比较两个 音频分段结果目录 是否一致，必须保证分段是一样的。
对应条件：文件名一致，且 课时、片段、text 字段完全相同。
"""

import json
import sys
from pathlib import Path


DIR_A = Path("/home/wcc/DataLabel/output_audio/自然语言处理/task")
DIR_B = Path("/home/wcc/DataLabel/output_audio/自然语言处理_v0/task")

WAVS_A = Path("/home/wcc/DataLabel/output_audio/自然语言处理/wavs")
WAVS_B = Path("/home/wcc/DataLabel/output_audio/自然语言处理_v0/wavs")


def extract_fields(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    keshi = obj["data"]["课时"]
    pian = obj["data"]["片段"]
    try:
        text = obj["predictions"][0]["result"][0]["value"]["text"][0]
    except (IndexError, KeyError):
        text = None
    return {"课时": keshi, "片段": pian, "text": text}


def compare_filenames(dir_a: Path, dir_b: Path, glob: str, label: str) -> int:
    set_a = {p.name for p in dir_a.glob(glob)}
    set_b = {p.name for p in dir_b.glob(glob)}
    only_a = sorted(set_a - set_b)
    only_b = sorted(set_b - set_a)
    common = set_a & set_b
    print(f"── {label} ──")
    print(f"  A ({dir_a.parent.name}/{dir_a.name}): {len(set_a)} 个文件")
    print(f"  B ({dir_b.parent.name}/{dir_b.name}): {len(set_b)} 个文件")
    print(f"  共同: {len(common)}  仅 A 有: {len(only_a)}  仅 B 有: {len(only_b)}")
    for tag, names in [("仅 A 有", only_a), ("仅 B 有", only_b)]:
        if names:
            print(f"  [{tag}]:")
            for n in names[:20]:
                print(f"    {n}")
            if len(names) > 20:
                print(f"    ... 共 {len(names)} 个")
    issues = len(only_a) + len(only_b)
    if issues == 0:
        print("  ✓ 文件名完全一一对应")
    print()
    return issues


def main():
    files_a = {p.name for p in DIR_A.glob("*.json")}
    files_b = {p.name for p in DIR_B.glob("*.json")}

    only_in_a = sorted(files_a - files_b)
    only_in_b = sorted(files_b - files_a)
    common = sorted(files_a & files_b)

    wavs_issues = compare_filenames(WAVS_A, WAVS_B, "*.wav", "wavs 文件名对比")

    print(f"── task 字段对比 ──")
    print(f"  A ({DIR_A.parent.name}/task): {len(files_a)} 个文件")
    print(f"  B ({DIR_B.parent.name}/task): {len(files_b)} 个文件")
    print(f"  共同: {len(common)}  仅 A 有: {len(only_in_a)}  仅 B 有: {len(only_in_b)}")
    print()

    if only_in_a:
        print(f"[仅 A 有] {len(only_in_a)} 个文件:")
        for name in only_in_a[:20]:
            print(f"  {name}")
        if len(only_in_a) > 20:
            print(f"  ... 共 {len(only_in_a)} 个")
        print()

    if only_in_b:
        print(f"[仅 B 有] {len(only_in_b)} 个文件:")
        for name in only_in_b[:20]:
            print(f"  {name}")
        if len(only_in_b) > 20:
            print(f"  ... 共 {len(only_in_b)} 个")
        print()

    mismatches = []
    errors = []

    for name in common:
        try:
            fa = extract_fields(DIR_A / name)
            fb = extract_fields(DIR_B / name)
        except Exception as e:
            errors.append((name, str(e)))
            continue

        diffs = {}
        for key in ("课时", "片段", "text"):
            if fa[key] != fb[key]:
                diffs[key] = (fa[key], fb[key])
        if diffs:
            mismatches.append((name, diffs))

    if errors:
        print(f"[解析出错] {len(errors)} 个文件:")
        for name, err in errors:
            print(f"  {name}: {err}")
        print()

    if mismatches:
        print(f"[字段不一致] {len(mismatches)} 个文件:")
        for name, diffs in mismatches[:50]:
            print(f"  {name}:")
            for key, (va, vb) in diffs.items():
                va_str = repr(va)[:80]
                vb_str = repr(vb)[:80]
                print(f"    {key}: A={va_str}  vs  B={vb_str}")
        if len(mismatches) > 50:
            print(f"  ... 共 {len(mismatches)} 个不一致")
        print()
    else:
        if not only_in_a and not only_in_b and not errors:
            print("✓ 两个目录完全一一对应，所有 课时、片段、text 均一致。")
        else:
            print("✓ 共同文件中 课时、片段、text 均一致。")

    total_issues = wavs_issues + len(only_in_a) + len(only_in_b) + len(mismatches) + len(errors)
    sys.exit(0 if total_issues == 0 else 1)


if __name__ == "__main__":
    main()
