# How to trace a result

Run the [top-level command](../README.md#run-locally) from the project root. It copies the Python scripts into a new folder, checks the input archives, extracts the measurements and starts the requested analysis. The run folder is self-contained.

## Follow a calculation

| Question | Code | Output under the run folder |
|---|---|---|
| Which measurements are eligible? | [prepare.py](prepare.py), [variable.py](variable.py) | `results/Calls_966.csv`, `results/Jobs_500.csv`, `results/variable_excluded.csv` |
| How does the selected sample affect the fit? | [model.py](model.py), [run.py](run.py) | `results/picks.csv`, `results/split_sizes.csv`, `results/predictions.csv` |
| Do hidden readings influence predictions? | [quick.py](quick.py), [check.py](check.py) | `quick/selected.csv`, `run.log` |
| What changes on the first call? | [first_calls.py](first_calls.py), [ablation.py](additional/tests/ablation.py) | `results/first_call_checks.csv`, `additional/tests/ablation_summary.csv` |
| How do different sample sizes and weights affect error? | [phase_weight.py](phase_weight.py), [explain.py](explain.py) | `results/phase_weight_checks.csv`, `results/call_readings_diagnostic.csv` |
| Were the models tuned on comparable inputs? | [validation.py](validation/tune/validation.py), [tree_cv.py](tree_cv.py) | `validation/tune/selections.csv`, `results/tree_cv_folds.csv`, `results/tree_cv_losses.csv` |
| How variable are the comparisons? | [paired_starts.py](additional/tests/paired_starts.py), [tree_cv.py](tree_cv.py) | `additional/tests/paired_starts.csv`, `results/tree_cv_pairs.csv` |
| What happens when jobs are added together? | [aggregate.py](aggregate.py) | `results/aggregate_energy.csv`, using only the rows where `scope=all` for the overall total |
| How do results change across workloads? | [duration.py](validation/wu/duration.py), [route.py](route.py), [windows.py](windows.py) | `validation/wu/duration_scores.csv`, `results/route_scores.csv`, `results/window_scores.csv` |
| How can I redraw a graph? | [render.py](../graphs/render.py) | [Graph guide and input map](../graphs/README.md) |

## Understand the comparisons

- **Training and evaluation.** The main call comparison fits on 467 October two-GPU calls. It evaluates 297 November calls in 33 sequences. The one-GPU measurements support a separate calibration test. For multilingual jobs, five folds keep every script of a language together.
- **Selecting readings.** One experiment chooses 47 readings by the expected reduction in uncertainty. Another compares 100 uniform samples of 47. Each estimator that uses phase measurements receives the same selected rows within a comparison. Measurement choices vary across samples. The November calls stay fixed.
- **Tuning.** The kernel and forest comparisons use grouped October folds. Tables III and V use tuned forests. Each forest considers six combinations of leaf size and candidate features. The kernel considers 144 settings. Tables VI and VII include fixed forest controls. The searches differ in size.
- **Retrospective scope.** The evaluation calls informed which analyses to examine. The uncertainty intervals describe these comparisons and should be interpreted cautiously, especially with only six starting lengths.
- **Units.** Total error is mean absolute percentage error. Share error is an absolute difference in percentage points. An estimate of 42% for a measured share of 40% is off by two percentage points. Phase error in joules averages the absolute errors of the two phases. A blank table cell means the corresponding comparison was unavailable.

## Inspect a completed full run

From the repository root, after running with `--out runs/my-test`, you can rerun the numerical checks without refitting.

```bash
cd runs/my-test
python verify_comparisons.py
python tables.py
```

The first command checks the matched comparisons, the effect of adding readings and the aggregate total. The second rewrites the seven tables and their verification file. On a mismatch, compare the unrounded value, expected precision and input files before interpreting the result. The checks signal failure with a nonzero exit status.

The optional `python benchmark_compact.py` in that same folder measures local CPU timing. The standard workflow skips this hardware-dependent step. Set the environment variable `TREE_WORKERS=1` before the full run to limit the forest comparison to one worker. Individual numerical fits use one thread.
