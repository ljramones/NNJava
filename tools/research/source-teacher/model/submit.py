from pathlib import Path
import json,sys,time
p=sys.argv[1]
assert p in ('smoke','dev','devswitch','devrandom','keydev','fresh','keyfresh')
d=Path(__file__).resolve().parent.parent/'control/queue'
f=d/(str(time.time_ns())+'-'+p+'.request.json')
tmp=f.with_suffix('.new');tmp.write_text(json.dumps({'phase':p})+'\n');tmp.replace(f);print(f)
