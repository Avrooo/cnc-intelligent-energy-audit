# A certification method for identifying the highest-energy machining operations

Code, results and figures for the paper *"A certification method for identifying the highest-energy machining operations from coarse meter reports and production records"* by Sakib Shahrear Avro.

A factory meter often reports only the total energy used so far, every few seconds or minutes. A report that covers parts of two operations does not show how the energy was divided between them. The method takes these reports and the known start and end times of the operations, and then

1. tests whether a list of the K highest-energy operations is proven by the data,
2. fetches the few missing readings that decide the question, in at most two requests for exact data and known operation boundaries,
3. returns a certified list, or says that the ranking cannot be certified.

This is research code tested on recorded data. It is not a plant system, and it does not measure energy savings.

## Check the results in one minute (no raw data needed)

Python 3.13 is recommended.

```bash
python -m pip install -r requirements.txt
python verify_repository.py                              # 42 file hashes and the archived results
python verify_network_logs.py                            # logs of the TCP prototype
python certification_paper/check_paper_numbers.py        # main numbers of the paper, from the tables
python certification_paper/check_theorem3.py             # Theorem 3 against a full search, 400 cases
python certification_paper/make_figures.py               # Figures 2 to 8 (Figure 1 needs the CMX600V files)
```

## Where to find things

| Place | Content |
|---|---|
| [`certification_paper/`](certification_paper/README.md) | **Everything added for the current paper**: figures, tables, new analyses, checks, and a list that links each table and figure to its script |
| Files named `CNC_*` in the main folder | The frozen method and its archived results. 42 files are protected by hashes in `CNC_MICHIGAN_freeze.json`, so they keep their names, place and content |
| `CNC_T01_T04.py` | The two-round procedure, `speculative()`, and full screened retrieval, `bulk()` |
| `CNC_FINAL_external.py` | Evaluation on the two reserved data sets |
| `CNC_FINAL_benchmark*`, `CNC_FINAL_noise*`, `CNC_FINAL_timestamp*`, `CNC_U_*` | Frozen benchmark, energy error, timing error |
| `CNC_V3_*`, `CNC_NETWORK_*`, `network_trial*.py` | Comparison with adapted rules; TCP prototype ([README_TCP.md](README_TCP.md)) |
| [`DATA_SOURCES.md`](DATA_SOURCES.md) | Where to download the public data sets and which file names to use |
| `figures/`, `manuscript_artwork/`, `V5_figure_data/`, `generate_*figures.py` | Figures of earlier versions of the paper. **Not used in the current paper** |
| [`docs/README_v1_archive.md`](docs/README_v1_archive.md) | README of release v1.0.0, with the steps for rerunning the full frozen benchmark |

## Repeat the new analyses on the original data

The raw data are not included. Download them from the providers listed in [DATA_SOURCES.md](DATA_SOURCES.md) and put them in one folder, for example `rawdata/`, which Git ignores. Then run

```bash
cd certification_paper
python replay_check.py ../rawdata
python cmx_ranking_by_interval.py ../rawdata
python cmx_additional_analyses.py ../rawdata
python cmx_followup_analyses.py ../rawdata
python cmx_gap_sensitivity.py ../rawdata
python graz_followup_analyses.py ../rawdata/w35nf2fw5m-1.zip
python make_figures.py ../rawdata
```

New files go to `certification_paper/rerun/`, so the archived tables are never overwritten.

## How to read the numbers

- The 174, 304, 972 and 1,566 cases in the paper are repeated evaluations of 12 production orders and 22 recordings. They are not independent experiments.
- The meter and clock error bounds are imposed test conditions. They are not specifications of the machines' meters or clocks.
- The analyses in `certification_paper/` were added after the frozen evaluation and are exploratory.
- A correct ranking shows which operations used the most energy. It does not show how much energy could be saved.

## Citation and data rights

Please cite the paper, the release of this repository that you used, and the original data providers. Citation details are in `CITATION.cff`. Release v1.0.0 is archived at https://doi.org/10.5281/zenodo.24987955 and does not contain the `certification_paper/` folder. The third-party data sets keep their own terms.

The scripts in `certification_paper/` were prepared with Claude Opus 5.5 (Anthropic), as declared in the paper.
