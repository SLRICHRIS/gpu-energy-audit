# Measurement sources

The runner verifies the three ZIPs against [SHA256SUMS](SHA256SUMS) and unpacks them into each run’s `source/` directory. No model weights or provider accounts are required. These are archived measurements. Repeating this analysis does not repeat the original GPU workload.

| Input | Coverage | What the analysis uses |
|---|---|---|
| [cache_raw.zip](cache_raw.zip) | 966 sequential H100 calls and shared-meter windows | Gross GPU joules before and after the first output token. Overlapping requests share one window total. |
| [raw.zip](raw.zip) | 506 multilingual jobs across five configurations | 500 jobs completed all 900 questions. Of those, 378 include a full-batch energy reading. |
| [husom.zip](husom.zip) | 5,099 earlier and 3,405 later Gemma calls | Total energy across reply lengths. The analysis excludes 17 later records with missing input counts. |

## Credit and reuse

**H100.** M. H. Sreenivasa, [What It Costs to Remember](https://arxiv.org/abs/2612.20495), [cached-context-energy](https://github.com/MEKHALA/cached-context-energy). Measurements and adaptations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The analysis selects comparable records, sums the readings across devices, derives fresh token counts, groups calls by session and adds estimates and errors.

**Multilingual jobs.** N. Deng et al., [The Language–Energy Divide](https://aclanthology.org/2026.emnlp-main.2113/), [original repository](https://github.com/MichiganNLP/language-energy-divide) and [dataset](https://huggingface.co/datasets/MichiganNLP/language-energy-divide). The adapted data retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The analysis selects complete jobs, sums readings, groups languages across scripts, calculates power and reports estimates and errors. The upstream repository notice and license are in the archive.

**Gemma.** E. J. Husom, A. Goknil, L. K. Shar and S. Sen, [LLM Inference Energy Consumption Dataset](https://huggingface.co/datasets/ejhusom/llm-inference-energy-consumption) and [study](https://arxiv.org/abs/2407.16893). The numeric extracts and adaptations use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The extracts retain the original row order and omit prompt and response text. The analysis converts units, separates GPU, CPU process and monitoring energy, and calculates estimates and errors. The archive includes the extraction script and source identifiers. None of the source authors endorses this analysis by supplying the data.

## Inspect the inputs

The first two archives contain upstream documentation and source manifests. The analysis checks the Git object identifiers in each manifest. The Gemma archive contains an optional network verification script, `husom/extract.py`. The standard runner works offline after installation.

The energy measurements are in joules, or in kWh converted to joules. Divide joules by 3,600 to obtain Wh. The emissions example uses the 2025 Mumbai average of 598 g CO₂e per kWh from [Google Cloud](https://cloud.google.com/sustainability/region-carbon). The actual grid mix is unknown. The example excludes host power, cooling and networking.
