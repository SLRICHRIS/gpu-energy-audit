# GPU energy audit

**How much of a request’s GPU energy went into producing its first token?**

A server may log the energy for an entire request and the time it took to produce the first token. Dividing the energy in proportion to time assumes that the GPU drew the same average power throughout. You can test this assumption here with archived measurements.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SLRICHRIS/gpu-energy-audit/blob/main/notebooks/GPU_Energy_Audit.ipynb) &nbsp; [Browse the six graphs](graphs/README.md) &nbsp; · &nbsp; [Inspect the data](data/README.md) &nbsp; · &nbsp; [Find a check](analysis/README.md)

**Run all 208 numerical checks** by opening the notebook in Colab and choosing **Runtime → Run all**. The notebook defaults to **full** mode. Step 6 shows how many entries passed in each table. The final cell offers a ZIP with the calculations and graphs.

## Choose a starting point

| I want to… | Start here |
|---|---|
| Understand the measurements | Read [the graph guide](graphs/README.md). Each graph has an explanation, an SVG preview and a print PDF. |
| Try the analysis without installing anything locally | Open [Colab](https://colab.research.google.com/github/SLRICHRIS/gpu-energy-audit/blob/main/notebooks/GPU_Energy_Audit.ipynb), select **quick** in step 1 and choose **Runtime → Run all**. |
| Rebuild every comparison | Select **full** in step 1 or run the full command below. Save the results ZIP before the Colab session ends. |
| Check a particular number | Open `tables/verification.csv` after a full run. Each row gives the calculated value, the expected value and the rounding check. |

Both modes run on a CPU. You do not need model weights, an inference server, a cloud account for the local run or an API key. The runner reads archived measurements and fits the estimators again. It never sends prompts to a model.

## Run locally

Use Python 3.12 in a fresh virtual environment. Download the repository as a ZIP and extract it, or clone it with Git. Run these commands from the folder containing this README.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --mode quick
```

On Windows PowerShell, replace the activation command with `.\.venv\Scripts\Activate.ps1`. Installation may need internet access. The analysis then works offline.

**Quick check.** This refits a reference model, changes the readings deliberately withheld from training and verifies that its predictions stay the same. It also checks the sum across 500 jobs and confirms that the two Gemma periods do not overlap. The terminal prints four `PASS` lines and the path to the run record.

**Full reproduction.** Run the following from the same environment. Allow several minutes or longer on a small CPU.

```bash
python reproduce.py --mode full --out runs/my-test
```

This includes the quick checks, fits the comparison models, repeats the sampling tests, and produces seven numerical tables and six graphs. It checks all 208 numerical entries at their reported precision. Reference values are used only for checking the outputs. The training code starts from measurement files.

Omit `--out` to create a fresh folder automatically. Existing output folders are protected. Each run includes the inputs and scripts it used. If a check fails, inspect `run.log` and the last completed step in `run.json` before trying again.

## Read the results

| Inside a run | What you can verify |
|---|---|
| `quick/summary.json` | Training and evaluation counts, measured and estimated energy, and the error in their aggregate |
| `quick/selected.csv` | Which requests supplied first-token readings |
| `tables/table1.csv` to `tables/table7.csv` | The comparisons, rounded for reading |
| `tables/verification.csv` | Every checked numerical entry, including the unrounded calculation |
| `graphs/` | Six plots rebuilt from the run in PDF, SVG and PNG |
| `results/`, `validation/` and `additional/` | Predictions, group assignments, tuning scores, ablations and paired comparisons |
| `run.json` and `run.log` | Seed, input and code fingerprints, package versions, stage times and diagnostics |

The quick run produces the `quick/` files and run records. The other outputs require a full run.

### Check a row in Table VI

Open `tables/table6.csv` and find **Uncoupled, joint settings**. This control keeps the settings selected for the joint fit and removes the link between total energy and the phase split. Its five entries cover total and share errors for calls and jobs, plus the error in the sum across 500 jobs. Filter `tables/verification.csv` by the same row name to see the calculations before rounding. [Follow the calculation](analysis/README.md#table-vi).

### Check the combined energy

Open `quick/jobs.csv`. Add the measured joules, then add the predicted joules separately. Divide each sum by 3,600,000 to obtain kilowatt-hours. The absolute difference between the sums, divided by the measured sum and multiplied by 100, is the aggregate percentage error. Individual errors can cancel in the sum.

## What the measurements cover

A **call** is one request and reply. Its first phase ends at the first output token. For a **batch job**, the measured phase covers time spent at full batch size. A shared meter can measure a **window** of overlapping requests, but it cannot tell us each request’s energy.

The H100 comparison uses a single model and 256-token replies. The evaluation period includes a software update and a change in cache precision. The 100 samples change which training readings are available and reuse the same evaluation calls. Gemma provides a separate test of total energy across reply lengths. The [data guide](data/README.md) explains the three sources, units, transformations and licenses.

A smaller estimation error means a more accurate estimate. It does not imply lower electricity consumption. The emissions example converts GPU energy with an illustrative regional grid factor.

## Repeating a run

Record the Git commit and save the output folder. Both the [notebook](notebooks/GPU_Energy_Audit.ipynb) and the [local runner](reproduce.py) use the same analysis scripts and pinned packages. To compare runs, start with the numerical tables. Runtime and figure metadata depend on the machine. For a detailed map of the checks and guidance on investigating mismatches, see the [analysis guide](analysis/README.md).
