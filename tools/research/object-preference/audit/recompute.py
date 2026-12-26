"""Offline recomputation with the already blinded, saved semantic adjudications."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(cmd,files):
    saved={p:sha(p) for p in files};assert saved,cmd
    for p in files:p.unlink()
    subprocess.run([sys.executable,'-B',*cmd],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    for p,h in saved.items():assert p.exists() and sha(p)==h,(p,h)
def paths(directory,names):return [ROOT/directory/n for n in names]
def main():
    fresh=json.loads((ROOT/'control/completed.json').read_text())['fresh_released']
    for bell in ([True,False] if fresh else [True]):
        d='score/results-bell' if bell else 'score/results'
        options=['--bell-only'] if bell else []
        checked(['score/analyze.py','score',*options],paths(d,['decision.json','curves.json','items.jsonl','document-results.jsonl','common-budget.json','parent-retention.json']))
        checked(['score/diagnose.py',*options],paths(d,['forced-values.jsonl','forced-vs-kl.jsonl','failure-stage.json']))
        checked(['score/behavior_readout.py' if (ROOT/'score/behavior_readout.py').is_file() else 'score/behavior_report.py',*options],paths(d,['behavior.md']))
    checked(['cold/diagnostics.py'],paths('cold',['cross-jvm.json','diagnostic-curves.jsonl']))
    checked(['audit/trajectory.py'],paths('audit',['trajectory.json']))
    if (ROOT/'runs/bell-fit/steps.jsonl').exists():
        checked(['fit/audit.py','--runs','runs','--out','audit/fit/positions.json'],paths('audit/fit',['positions.json']))
        checked(['fit/report.py','--runs','runs','--out','audit/fit'],paths('audit/fit',['probabilities.csv','cost-curves.csv','preference-effects.csv','fit-summary.json']))
    checked(['handoff/export.py'],paths('handoff',['pair-answers.csv','costs.csv']))
if __name__=='__main__':main()
