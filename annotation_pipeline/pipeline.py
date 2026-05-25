import json
import os
from annotation_pipeline.merge import PunctuationMerger, DurationMerger
from annotation_pipeline.multitask import convert_to_multitask_jsonl, convert_full_wavs_to_multitask_jsonl
from annotation_pipeline.extract_wavs import extract

class Pipeline():
    def __init__(self, workspace, course):
        self.workspace = workspace
        self.course = course
        self.output_dir = os.path.join(workspace, 'final_results')
        os.makedirs(self.output_dir, exist_ok=True)

    def run(self, gt_path):
        gt = json.load(open(gt_path, 'r', encoding='utf-8'))
        
        merged = PunctuationMerger().merge(gt)
        merged = DurationMerger(min_s=1.0, max_s=15.0).merge(merged)

        merged_path = os.path.join(self.output_dir, 'merged.json')
        with open(merged_path, 'w', encoding='utf-8') as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)

        full_wavs_wo_gt = os.path.join(self.workspace, "full_wavs_wo_gt")
        full_wavs_dir = os.path.join(self.workspace, "full_wavs")
        out_dir = os.path.join(self.output_dir, "wavs_v1")
        out_json_path = os.path.join(self.output_dir, "merged_v1.json")
        extract(
            merged_path,
            full_wavs_dir,
            out_dir,
            self.course,
            out_json_path,
            full_wavs_wo_gt_dir=full_wavs_wo_gt,
        )

        multitask_path = os.path.join(self.output_dir, 'multitask.jsonl')
        convert_to_multitask_jsonl(out_json_path, multitask_path)

        full_wavs_multitask_path = os.path.join(self.output_dir, 'full_wavs_multitask.jsonl')
        convert_full_wavs_to_multitask_jsonl(out_json_path, full_wavs_multitask_path)
