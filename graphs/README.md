# GPU energy graphs

A **call** is one request and its reply. A **job** is a batch of questions. For a call, the split occurs when the model returns its first token. For a job, the split separates time at full batch size from time spent filling or draining the batch.

The PDFs are the original print figures. The SVGs show the same data with larger labels for reading on screen. Both formats stay sharp when enlarged.

[Rebuild the graphs](#rebuild-the-graphs) · [Data and reuse](#data-and-reuse) · [Project guide](../README.md)

## 1. Does the share of time match the share of energy?

Each point represents one call. A point above zero means the first phase used a larger fraction of energy than its fraction of elapsed time. A point below zero means it used a smaller fraction. The two labels mark consecutive calls in the same sequence.

![Scatter plot of the gap between energy and time shares before the first token. The two highlighted calls lie on opposite sides of zero.](01-time-and-energy.svg)

[Print PDF](01-time-and-energy.pdf) · [View SVG](01-time-and-energy.svg) · Input `Calls_966.csv`, November rows

## 2. Does the position of a call matter?

Each point averages 33 sequences at one position. Subtract measured energy before the first token from the estimate to get signed error in joules (J). Negative values indicate underestimation. Errors of opposite signs can cancel in an average.

![Mean signed first-phase energy error for two ways of splitting the total, shown over nine calls in sequence.](02-call-position.svg)

[Print PDF](02-call-position.pdf) · [View SVG](02-call-position.svg) · Input `call_diagnostics.csv`, grouped by `turn`

## 3. How much can a sample of readings tell us?

The horizontal axis shows the percentage of eligible training records for which the model sees a phase reading. The percentages are unevenly spaced in value but evenly spaced on the graph. The vertical axis compares the reduction in share error at each step with the reduction from using all readings. Both reductions start from the same fit with totals alone.

![Two curves compare the fraction of the full improvement recovered from different samples of phase readings for calls and jobs.](03-reading-budget.svg)

[Print PDF](03-reading-budget.pdf) · [View SVG](03-reading-budget.svg) · Input `metrics.csv`, rows where `subset` is `all`

## 4. How does earlier context affect prediction error?

Each pair of bars compares fixed settings with settings chosen by validation on groups of training calls. The horizontal axis counts tokens already in the context at the start of the sequence. Mean absolute percentage error (MAPE) averages the absolute percentage difference between predicted and measured total energy. Lower bars indicate smaller errors.

![Paired bars compare total energy errors across six starting context lengths.](04-context-length.svg)

[Print PDF](04-context-length.pdf) · [View SVG](04-context-length.svg) · Input `call_diagnostics.csv`, grouped by `length`

## 5. How sensitive is calibration to the readings chosen?

These comparisons start with measurements from one GPU and evaluate estimates for two GPUs. For calibration, choose one of three readings at each of five prompt lengths. Each dot gives the median error and the line spans the full range across all 243 choices. Direct scaling doubles the one-GPU estimate without local readings, so it gives one value.

- **One power factor** applies the same multiplier to both doubled phase estimates.
- The **two local powers** model estimates a constant wattage for each phase from the five two-GPU totals and phase durations alone.
- With **two fitted factors**, we scale each doubled phase estimate separately, then divide the corrected total using the original phase share.

![Horizontal ranges show how much prediction error varies when the readings used to calibrate a two-GPU estimate change.](05-gpu-transfer.svg)

[Print PDF](05-gpu-transfer.pdf) · [View SVG](05-gpu-transfer.svg) · Input `phase_transfer_combinations.csv`, direction `1_to_2` and session `November`

## 6. Do token counts track estimated emissions?

Each point represents 900 questions in one language and script. Both axes use a logarithmic scale. The graph converts measured GPU electricity into estimated emissions with a single illustrative factor of 598 g CO₂e/kWh. Applying the same factor to every job preserves their energy ranking. The two Hindi examples illustrate an association. The measurements cannot isolate the effect of script.

![Total token counts and estimated GPU emissions for 122 jobs with two Hindi scripts highlighted.](06-token-counts.svg)

[Print PDF](06-token-counts.pdf) · [View SVG](06-token-counts.svg) · Input `Jobs_500.csv`, setup `Qwen3-8B_0shot`

## Rebuild the graphs

From the repository root, follow the [setup instructions](../README.md). A full run generates all six graphs alongside the numerical results.

```bash
python reproduce.py --mode full --out runs/my-test
```

To redraw the graphs from an existing run without fitting the models again, point `--analysis` to the directory containing `results/`.

```bash
python graphs/render.py --analysis runs/my-test --out runs/my-test/graphs
```

[The plotting script](render.py) writes PDF, SVG and PNG files. Each output uses the same numbered filename as the corresponding graph above. The script checks the expected groups and sample counts and leaves the original print figures in this folder intact.

## Data and reuse

- Graphs 1 through 5 use measurements by M. H. Sreenivasa from [Cached Context Energy](https://github.com/MEKHALA/cached-context-energy), provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Graphs 3 and 6 use measurements by N. Deng and colleagues from [The Language–Energy Divide](https://github.com/MichiganNLP/language-energy-divide), with the [dataset](https://huggingface.co/datasets/MichiganNLP/language-energy-divide) provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- Graph 6 uses the 2025 Mumbai average from [Google Cloud regional carbon data](https://cloud.google.com/sustainability/region-carbon) as an example. The actual electricity mix is unknown.

The adaptations include filtering, grouping, calculating errors and converting units. These graphs are available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). When sharing them, credit this repository and the relevant data providers, link the license and identify any changes.
