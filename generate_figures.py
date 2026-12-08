"""Rebuild V8 figures after the authorized CMX input files have been staged."""
from pathlib import Path
import subprocess, sys, shutil
R=Path(__file__).resolve().parent
for name in ("ts_load_profile_CMX600V.txt", "CNC_FINAL_CMX_events.csv"):
    if not (R/name).is_file(): raise SystemExit(f"Missing {name}; follow DATA_SOURCES.md first")
for script in ("CNC_V5_figures.py","generate_v8_split_figures.py"):
    subprocess.run([sys.executable,str(R/script)],cwd=R,check=True)
out=R/"figures_rebuilt";out.mkdir(exist_ok=True)
for i in range(1,14):
    for ext in ("png","pdf","svg"):
        src=(R/"V8_figures"/f"Fig{i:02}.{ext}") if i in (1,7) else (R/"V5_figures"/f"Fig{i-1:02}.{ext}")
        shutil.copy2(src,out/f"Fig{i:02}.{ext}")
print("Rebuilt 13 figures in",out)
