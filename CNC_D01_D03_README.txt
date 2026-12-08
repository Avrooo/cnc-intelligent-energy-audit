D01–D03 retrospective acceleration benchmark
Run from /mnt/data with original CNC files and supporting Python modules:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python CNC_D01_D03.py 500Hz
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python CNC_D01_D03.py 1Hz 12
Development: 7 recordings, four phases, K=1,3,5 (84 configurations).
External: 12 evenly spaced eligible segments by source order, phases 0 and 2, K=1,3,5 (72 configurations). Selection is deterministic, not a new untouched test set.
Methods: original PMCA; screen (Kth lower bound screening with 0.002 guard plus restructured geometry construction); cache (same screening and geometry, with interval geometry cache); selective (cache plus reuse of a remaining plan if updated predicted certificate passes margin check). Full-event certification uses acquired observations only. Geometry cache never stores unobserved actual energy. Solver uses 0.25 s limit, no presolve. No solver warm starts implemented. Timing is wall clock per decision with four processes and rotating order; concurrent load and solver timing can influence results. No claim of isolated D01 timing effect, industrial latency, or new external generalization.
Matched files join prior PGTO, original critical-split and offline oracle counts on identical configuration keys. Offline oracle is hindsight; prior results are not new runtime measurements.
