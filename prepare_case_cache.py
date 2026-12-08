"""Rebuild local case cache from authorized raw inputs. Run in the documented container."""
from CNC_FINAL_robustness import prepare,verify,R
import pickle
verify()
for n in ['ts_load_profile_CMX600V.txt','CNC_FINAL_CMX_events.csv','w35nf2fw5m-1.zip']:
    if not (R/n).is_file(): raise SystemExit(f'Missing {n}; see DATA_SOURCES.md')
cases=prepare(); assert len(cases)==34
with (R/'CNC_FINAL_case_cache.pkl').open('wb') as f: pickle.dump(cases,f)
print('Prepared',len(cases),'groups; cache is local only.')
