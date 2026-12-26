"""Reproduce current comparisons from shipped verified terrestrial outputs."""
from pathlib import Path
import subprocess, sys, json, csv, math
root=Path(__file__).resolve().parent
for script in ('gca_lifecycle.py','gca_cost.py','gca_timber.py','gca_crops.py','gca_figures_lifecycle.py','gca_figures_cost.py','gca_figures_crops.py'):
    subprocess.run([sys.executable,str(root/script)],cwd=root,check=True)
a=json.loads((root/'gca_lifecycle_results.json').read_text())['rows']
b=json.loads((root/'gca_cost.json').read_text())['rows']
assert len(a)==len(b)==5
rows=[]
for x,y in zip(a,b):
    assert x['life_y']==y['life_y']==4
    assert math.isclose(x['annual_tokens'],y['annual_tokens'],rel_tol=1e-10)
    rows.append(dict(platform=x['platform'],scenario=x['scenario'],life_y=x['life_y'],annual_tokens=x['annual_tokens'],carbon_t_per_trillion=x['t_per_trillion'],cost_usd_per_trillion=y['net_usd_per_trillion'],premium_vs_campus_pct=y['premium_pct'],carbon_t_per_trillion_at_160_tokens_gpu_s=x['t_per_trillion']*6.25,cost_usd_per_trillion_at_160_tokens_gpu_s=y['net_usd_per_trillion']*6.25))
with (root/'gca_headline.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
