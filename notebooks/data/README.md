# Sample data for notebooks/workflow.ipynb

`synthetic-dataset/` is a `datakit build` dataset folder of two synthetic sessions (30 s each),
made by the suite's end-to-end pipeline:

```bash
python e2e/pipeline.py WORK --sessions 2 --duration 30     # in mesokit-schema
cp WORK/dataset/* notebooks/data/synthetic-dataset/
```

Each session's L_MOp ΔF/F follows running speed 0.25 s later (the truth `mesofield synth` builds in).
