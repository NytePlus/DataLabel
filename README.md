## 一、数据标注网站

### 1. run label studio

see [link](https://blog.csdn.net/gitblog_01147/article/details/152058586)

need reset
```
sudo rm -rf data/label_studio
mkdir -p data/label_studio
sudo chown :0 data/label_studio
```

```bash
docker-compose up
``` 

## 二、canvas数据准备
```mermaid
graph TD
  %% --- 样式 ---
  classDef dataBox fill:#FFF8DC,stroke:#D2B48C,stroke-width:2px,color:#5C4033,rx:5px,ry:5px
  classDef codeBox fill:#E3F2FD,stroke:#1976D2,stroke-width:2px,color:#0D47A1

  %% --- 输入 ---
  D_a[/"📁 class_raw/课程名/<br/>课程名(第N讲)/ 视频 + 字幕"/]:::dataBox

  %% --- 入口与编排 ---
  C_main["audio_pipeline/main.py<br/>discover_courses → 逐课处理"]:::codeBox

  %% --- 核心模块 ---
  C_loc["directory_structure.py<br/>ChineseNumberedLectureLocator"]:::codeBox
  C_seg["audio_segment.py<br/>SubtitlesSegmenter"]:::codeBox
  C_pipe["pipeline.py<br/>process_course"]:::codeBox

  %% --- 输出 ---
  F_wavs[/"📁 output_audio/课程名/wavs/<br/>句子级 wav"/]:::dataBox
  F_meta[/"📄 output_audio/课程名/meta.json"/]:::dataBox
  F_task[/"📁 output_audio/课程名/task/<br/>Label Studio 单条 json"/]:::dataBox
  F_full[/"📁 output_audio/课程名/full_wavs_wo_gt/<br/>整讲 wav（无 gt 合并）"/]:::dataBox
  F_out[/"📁 output_audio/课程名/outside_wavs/<br/>辅助音频"/]:::dataBox

  D_a --> C_main
  C_main --> C_loc
  C_loc --> C_seg
  C_seg --> C_pipe
  C_pipe ==> F_wavs
  C_pipe ==> F_meta
  C_pipe ==> F_task
  C_pipe ==> F_full
  C_pipe ==> F_out
```

入口（项目根目录）：`python -m audio_pipeline.main`。若 `output_audio/课程名/meta.json` 已存在则跳过该课程。核心步骤：按讲次定位视频 → 字幕对齐切段（约 ≤10s）→ 重命名集中写入 `wavs/`，并写 `meta.json` 与 `task/`，整讲 wav 写入 `full_wavs_wo_gt/`（供 `extract_wavs` 与 `merged.json` 合成 `full_wavs/`）。

## 三、标签后处理
```mermaid
graph TD
classDef dataBox fill:#FFF8DC,stroke:#D2B48C,stroke-width:2px,color:#5C4033,rx:5px,ry:5px
classDef codeBox fill:#E3F2FD,stroke:#1976D2,stroke-width:2px,color:#0D47A1
classDef patchData fill:#F3E5F5,stroke:#8E24AA,stroke-width:2px,stroke-dasharray:5 3,color:#4A148C,rx:5px,ry:5px
classDef patchCode fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,stroke-dasharray:5 3,color:#311B92

D_gt[/"📄 gt.json"/]:::dataBox
C_main["annotation_pipeline/main.py"]:::codeBox
F_merged[/"📄 merged.json"/]:::dataBox

C_ext["extract_wavs.py"]:::codeBox
D_wo_gt[/"📁 output_audio/课程名/full_wavs_wo_gt/"/]:::dataBox
F_full_out[/"📁 output_audio/课程名/full_wavs/<br/>由 merged 合成"/]:::dataBox
F_v1[/"📁 wavs_v1/<br/>合并段 wav"/]:::dataBox
F_outj[/"📄 merged_v1.json<br/>audio 已填路径"/]:::dataBox

C_multi["multitask.py"]:::codeBox
F_mt_hist[/"📄 multitask.jsonl"/]:::dataBox
F_mt_full[/"📄 full_wavs_multitask.jsonl"/]:::dataBox

D_video[/"📁 class_raw/课程名/<br/>课程名(第N讲)/video/{0,1}.mp4"/]:::patchData
C_slide["scripts/patch_slide.py"]:::patchCode
F_slides[/"📁 slides/<br/>段终点截图 *.jpg"/]:::patchData
F_mt_img[/"📄 slides/multitask.jsonl"/]:::patchData

D_gt --> C_main
C_main ==> F_merged
F_merged --> C_ext
D_wo_gt --> C_ext
C_ext ==> F_full_out
C_ext ==> F_v1
C_ext ==> F_outj
F_outj --> C_multi
C_multi ==> F_mt_hist
C_multi ==> F_mt_full

F_outj -.-> C_slide
F_mt_hist -.-> C_slide
D_video -.-> C_slide
C_slide -.->|ffmpeg 截帧| F_slides
C_slide -.-> F_mt_img
```

典型用法：merge 写出 `merged.json` → `extract_wavs`（`--full-wo-gt`、`--full`、`--out-json merged_v1.json` 等）由 `full_wavs_wo_gt` 与 merged 生成 `full_wavs`，再得到 `wavs_v1` 与带 `audio` 的 JSON → 对 `merged_v1.json` 运行 `annotation_pipeline/multitask.py`：`convert_to_multitask_jsonl` → `multitask.jsonl`；`convert_full_wavs_to_multitask_jsonl` → `full_wavs_multitask.jsonl`。

补丁步骤（图中紫色虚线框）：`scripts/patch_slide.py` 以 `merged_v1.json` 的 `full_wavs_wo_gt_t0 + start_time + time`（无该字段则用 `start_time + time`）再加视频 5 分钟偏移定位每段结束时刻，从 `class_raw/课程名/课程名(第N讲)/video/{0,1}.mp4` 用 ffmpeg 截一帧（课时 1、4、5 用 `0.mp4`，其余用 `1.mp4`），写入 `slides/`，同时基于 `multitask.jsonl` 生成 `slides/multitask.jsonl`：`task` 改为 `image`，新增 `image` 字段为相对路径 `slides/xxx.jpg`。

## 三、TODO
1. 一开始要有ppt作为参考