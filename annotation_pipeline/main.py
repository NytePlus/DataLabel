from annotation_pipeline.pipeline import Pipeline

pipeline = Pipeline(workspace='output_audio/自然语言处理/', course='自然语言处理')

pipeline.run(gt_path='gt26-04-28-patched.json')