import json
from pathlib import Path
r=Path(__file__).resolve().parents[1]
for d in sorted((r/'runs').iterdir(),key=lambda p:p.stat().st_birthtime):
    c=d/'complete.json';a=d/'answers.jsonl';cmd=d/'command.json'
    if not cmd.exists():continue
    p=json.loads(cmd.read_text())
    total=p['jobs']*p['options']['epochs']
    completed=len(a.read_text().splitlines()) if a.exists() else 0
    wall=round(json.loads(c.read_text())['elapsed_seconds'],1) if c.exists() else None
    print(f"{d.name:22} {completed:4}/{total:<4} {str(wall)+' s' if wall else 'running'}")
