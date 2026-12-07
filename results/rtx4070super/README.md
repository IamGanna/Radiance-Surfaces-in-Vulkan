# NVIDIA GeForce RTX 4070 SUPER (Thanakrit)

Not run yet. From the repository root, after a Release build and the bake (`app --bake`):

```
python eval/run_all.py --out results/rtx4070super --ingp-ms <ms>
```

`<ms>` is INGP-RFL's pose-0 volume frame time on this GPU from `py -3.11 tools/bench_ingp_rfl.py`.
Commit summary.md, summary.json, timings.png and ablations.png from this folder (not captures/).
