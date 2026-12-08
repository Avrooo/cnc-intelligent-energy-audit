# Physics-guided intelligent information acquisition for reliable energy-audit decisions in CNC manufacturing

Research code and numerical evidence accompanying the preserved V10 manuscript prepared for the *Journal of Intelligent Manufacturing*. This is a research reproduction archive, not a deployed industrial historian or an accepted article.

## What the method does

Given periodic cumulative-energy observations and known disjoint manufacturing-event intervals, the primary method screens irrelevant events, predicts feasible cumulative values, prunes a predicted retrieval batch, and verifies the decision with actual returned values. If needed, screened fallback completes the nominal procedure in at most two rounds under its assumptions. The separate moving-threshold refinement and clock-uncertainty extension are exploratory follow-up investigations.

## Quick start (no original datasets required)

Install Python 3.13 and dependencies, then run the snapshot/synthetic check:

```bash
python -m pip install -r requirements.txt
python verify_repository.py
python verify_network_logs.py
```

The check validates 42 unchanged code hashes, the archived correctness and execution counts, and a small synthetic replay. It does not rerun the complete real-data benchmarks.

## Reproduce the real-data studies

The original experimental scripts deliberately retain their hard-coded `/mnt/data` paths and original bytes so the freeze hashes remain valid. On Windows, macOS or Linux, Docker is the recommended compatibility route. From the extracted repository directory:

```bash
docker build -t cnc-audit .
docker run --rm -it -v "${PWD}:/mnt/data" cnc-audit bash
```

On Windows PowerShell `${PWD}` resolves to the current directory; use a Docker-accessible local directory. On native Linux you may instead place a working copy at `/mnt/data`, install the requirements, and run commands there. Use a disposable working copy to avoid replacing the archived CSVs. Stage the authorized original files listed in [DATA_SOURCES.md](DATA_SOURCES.md).

Run inside the container:

```bash
python CNC_FINAL_external.py germany
python CNC_FINAL_external.py graz
python prepare_case_cache.py
```

Then, for a fresh rerun (the scripts otherwise resume from existing outputs):

```bash
rm -f CNC_FINAL_benchmark.csv CNC_FINAL_noise.csv
python CNC_FINAL_benchmark.py CMX600V
python CNC_FINAL_benchmark.py Graz
python CNC_FINAL_robustness.py timestamp
python CNC_FINAL_robustness.py noise
python CNC_FINAL_oracle_robust.py
python CNC_FINAL_robust_summary.py
python CNC_U01_U04.py
python CNC_U_summary.py
python CNC_V3_comparison.py
python CNC_V3_batch.py
python CNC_V3_direct.py
python CNC_U05_audit.py
python CNC_V3_audit.py
python generate_figures.py
```

The case cache is regenerated locally and must not be loaded from an untrusted source. Timing and bootstrap summaries derived from new timings may differ; keep the archived CSVs as the paper's reported snapshot. Earlier development scripts are included for transparency, not an instruction to retune the frozen algorithm. The Michigan audit script writes a new freeze manifest at import, so run Michigan-only replication in a separate disposable copy; never overwrite the original 42-file manifest used for the reserved validation.

## Repository guide

| File or group | Purpose |
|---|---|
| `CNC_T01_T04.py`, `speculative()` | Primary two-round policy; screened bulk and related comparators |
| `CNC_E11_E17.py`, `CNC_PMCA.py`, `CNC_LIGHT.py`, `CNC_COST.py` | Bound evaluation, prospective profile and supporting algorithms |
| `CNC_MICHIGAN_freeze.json` | Original 42-file freeze manifest (historical filename) |
| `CNC_FINAL_external.py`, `CNC_FINAL_*results.csv` | Reserved-data validation and data audits |
| `CNC_FINAL_benchmark.py`, `CNC_FINAL_benchmark*.csv` | Controlled comparisons: 9,156 executions |
| `CNC_FINAL_robustness.py`, `CNC_FINAL_noise*.csv`, `CNC_FINAL_timestamp*.csv` | Bounded error tests and full-information reference |
| `CNC_U01_U04.py`, `CNC_U_results.csv` | Secondary timestamp extension: 21,504 evaluations |
| `CNC_V3_comparison.py`, `CNC_V3_batch.py`, `CNC_V3_direct.py` | Follow-up CAS-inspired comparisons and moving-threshold refinement |
| `CNC_U05_audit.py`, `CNC_V3_audit.py` | Proof and implementation verification |
| `figures/` | Archived 13 V8 figure masters, PNG, PDF and SVG |
| `generate_figures.py`, `CNC_V5_figures.py`, `generate_v8_split_figures.py` | Rebuild figures with original numbering mapped to V8 |
| `V5_figure_data/` | Archived summaries and illustrative data; excludes raw source copies |
| `CNC_*README.txt` | Phase-level protocol and historical instructions |

## Scope and reported evidence

The reserved benchmark covers 174 configurations from 22 Graz recordings and 12 CMX600V production orders: 155 margin-eligible certifications and 19 appropriate abstentions. The reported combined-cost reductions of 22.1–45.6% refer to the strongest original comparators in the specified low-bandwidth profile. Later matched-batch adapters are competitive in some groups; the method is not uniformly faster. The main benchmark uses modeled communication costs; the added TCP prototype measures loopback request–response time with application-level link emulation. No factory network was measured. The robustness extension is not subject to the primary two-round guarantee, and its shared-offset results are not independent validation. Calibration and joint error validation remain open.

## Citation and release

Cite the manuscript by its title above, the repository release when published, and the original data providers in DATA_SOURCES.md. No journal acceptance or DOI is asserted. Choose a code license only after author/institutional approval; third-party datasets retain their own terms. See [PUBLICATION_CHECKLIST.md](PUBLICATION_CHECKLIST.md).

## V10 TCP historian validation

The V10 addition includes the archived 495 executions across eleven completed configurations, five policies, three network profiles and three repetitions. All 405 eligible runs certified; 90 ineligible runs abstained; no incorrect certificates were recorded. The low-bandwidth pooled median reduction is 24.2% versus screened bulk and 6.4% versus CAS-inspired row batching. This is a small, previously examined subset with application-level pacing, not independent factory validation. See [README_TCP.md](README_TCP.md) for the protocol, incomplete case and rerun instructions. `CNC_NETWORK_source_medians.csv` additionally provides source-specific timing summaries.

The archived V8 code-generated figure masters are unchanged. `manuscript_artwork/` separately holds the exact 13 embedded images from the preserved V10 manuscript and a byte-match manifest; not all of these later images are identical to the archived programmatic masters. Review provenance and the known Figure 6 flowchart inconsistency before publication. No provenance certification is asserted for later artwork.

The CMX event table supplied in the TCP archive is a derived staging input and remains ignored by Git pending authorization; regenerate it from authorized sources when needed. The original raw histories are not included. Do not publish any restricted source-derived data or artwork without permission.

The complete V10 supplement is provided separately as Online Resource 1. No DOI or license is invented.
