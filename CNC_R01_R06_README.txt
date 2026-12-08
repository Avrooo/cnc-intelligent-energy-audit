R01-R06: cumulative-energy decision certificates
Data: original CNC ZIP and data_v1_0_1.csv (not redistributed).
Run from /mnt/data with Python, numpy, pandas, scipy (milp), and supporting scripts.
python CNC_R01_R06.py verify
python CNC_R01_R06.py 500Hz
python CNC_R01_R06.py 1Hz
The first command verifies the offline partition optimizer against exhaustive enumeration. The other commands evaluate the offline optimizer and the two-step acquisition policy. The corrected oracle uses HiGHS presolve=False and threshold separation epsilon=0.001 in the source energy units; returned certificates are independently checked. The *_comparison_*.csv files merge results with historical baselines. PGTO is pred_threshold; original is critical_split; simple critical-pair is critical_width. Query values are acquired retrospectively from recorded cumulative power integrals; the offline optimizer explicitly has hindsight access to all candidate values. The policy uses only currently available measurements to predict subsequent acquisitions. Timing is indicative, not controlled. The external dataset is a discrete positive spindle-power proxy and not continuous energy metering. No live controller test. The offline problem is restricted to event-boundary query candidates and assumes exact timestamps and conservation.
