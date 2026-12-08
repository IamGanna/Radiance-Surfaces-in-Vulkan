# Results, one folder per GPU

Each folder holds the output of one `eval/run_all.py` run on that GPU (Release build):
`summary.md` (tables), `summary.json` (the same numbers), `timings.png`, `ablations.png`.
The 200-image captures are not committed (`results/*/captures/` is ignored).

| Folder | GPU | Who | Path A anti-aliasing |
|---|---|---|---|
| [rtx3070/](rtx3070/) | NVIDIA GeForce RTX 3070 Laptop GPU | Pattharakorn | 2x2 SSAA (and the no-AA row) |
| [radeon860m/](radeon860m/) | AMD Radeon 860M (integrated) | Kantinun | none (run before SSAA existed) |
| [rtx4070super/](rtx4070super/) | NVIDIA GeForce RTX 4070 SUPER | Thanakrit | 2x2 SSAA (and the no-AA row) |

To add or refresh a GPU (from the repository root, after `cmake --build build --config Release`):

```
python eval/run_all.py --out results/<gpu> [--ingp-ms <INGP-RFL ms on that GPU>]
```

`--ingp-ms` comes from `py -3.11 tools/bench_ingp_rfl.py` on the same GPU (NVIDIA only); without it
the speed-up target is left open. `--ssaa-a 1` turns path A's supersampling off (for a GPU where
2x2 does not fit the 8 ms budget); the default is 2.

`rtx3070/no_aa_run/` is the earlier RTX 3070 run without anti-aliasing, kept for comparison;
`rtx3070/logs/` and `rtx3070/aa_experiment/` hold the benchmark logs behind the AI log entries.
