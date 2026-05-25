import json


def convert_to_multitask_jsonl(input_file, output_file):
    # 1. 读取原始 JSON 数据
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 2. 按"课时"对数据进行分组
    lessons = {}
    for item in data:
        keshi = item.get('课时')
        if keshi not in lessons:
            lessons[keshi] = []
        lessons[keshi].append(item)

    output_records = []

    # 3. 处理每个课时的数据
    for keshi, items in lessons.items():
        # 按照"片段"从小到大排序，确保时间顺序正确
        items.sort(key=lambda x: x.get('片段', 0))

        # 用于存储当前课时的历史 target (滑动窗口)
        history_buffer = []

        for item in items:
            item_id = item['id']

            # 新格式：transcription 直接作为顶层字段
            target_text = item.get('transcription', '')

            # 提取并替换音频路径
            raw_path = item['audio']
            prefix = "/label/data/local-files/?d="
            clean_path = raw_path[len(prefix):] if raw_path.startswith(prefix) else raw_path
            final_path = f"https://dlc.sjtu.edu.cn/output_audio/{clean_path}"

            # 获取 history：取 history_buffer 的最后 10 个元素进行拼接
            history_text = "".join(history_buffer[-10:])

            record = {
                "key": item_id,
                "task": "history",
                "target": target_text,
                "path": final_path,
                "samples": 0,
                "history": history_text
            }
            output_records.append(record)

            # 将当前的 target 追加到 history_buffer 中，供后面的片段使用
            history_buffer.append(target_text)

    # 4. 将最终结果按 key(id) 排序，恢复原始顺序
    output_records.sort(key=lambda x: x['key'])

    # 5. 写入 JSONL 文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for record in output_records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    print(f"转换完成！共处理 {len(output_records)} 条数据，已保存至 {output_file}")


def convert_full_wavs_to_multitask_jsonl(input_file, output_file):
    # 1. 读取原始 JSON 数据
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 2. 按"课时"对数据进行分组
    lessons = {}
    for item in data:
        keshi = item.get('课时')
        if keshi not in lessons:
            lessons[keshi] = []
        lessons[keshi].append(item)

    output_records = []

    # 3. 处理每个课时，拼接所有片段的 target，并取 full wav 路径
    for keshi, items in lessons.items():
        items.sort(key=lambda x: x.get('片段', 0))

        all_targets = []
        first_clean_path = None

        for item in items:
            # 新格式：transcription 直接作为顶层字段
            target_text = item.get('transcription', '')
            all_targets.append(target_text)

            if first_clean_path is None:
                raw_path = item['audio']
                prefix = "/label/data/local-files/?d="
                clean_path = raw_path[len(prefix):] if raw_path.startswith(prefix) else raw_path
                parts = clean_path.split("/")
                filename = parts[-1]  # e.g. 自然语言处理_1_0001.wav
                stem = "_".join(filename.replace(".wav", "").split("_")[:-1])  # 自然语言处理_1
                course_dir = "/".join(parts[:-2])  # e.g. 自然语言处理
                first_clean_path = f"{course_dir}/full_wavs/{stem}_full.wav"

        concatenated_target = "".join(all_targets)
        final_path = f"https://dlc.sjtu.edu.cn/output_audio/{first_clean_path}"

        record = {
            "key": items[0]['id'],
            "task": "full",
            "target": concatenated_target,
            "path": final_path,
            "samples": 0,
        }
        output_records.append(record)

    # 4. 按 key 排序
    output_records.sort(key=lambda x: x['key'])

    # 5. 写入 JSONL 文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for record in output_records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    print(f"转换完成！共处理 {len(output_records)} 条数据（每条对应一个课时），已保存至 {output_file}")


# 使用示例
if __name__ == "__main__":
    convert_to_multitask_jsonl('merged_v1.json', 'multitask.jsonl')
    convert_full_wavs_to_multitask_jsonl('merged_v1.json', 'full_wavs_multitask.jsonl')
