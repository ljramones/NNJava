"""Inspect public model inventory and project releases for a traceable single-pass SFT checkpoint."""
from pathlib import Path
import json
from urllib.request import Request, urlopen
from datetime import datetime, timezone
here=Path(__file__).resolve().parent
urls={
 "hf_author_models":"https://huggingface.co/api/models?author=oahzxl&limit=1000",
 "hf_loopres_models":"https://huggingface.co/api/models?search=LoopRes&limit=1000",
 "github_releases":"https://api.github.com/repos/NUS-HPC-AI-Lab/LoopRes/releases?per_page=100",
 "github_tags":"https://api.github.com/repos/NUS-HPC-AI-Lab/LoopRes/tags?per_page=100",
 "hf_sft_dataset":"https://huggingface.co/api/datasets/oahzxl/LoopRes-Qwen3-SFT"
}
r={"checked_utc":datetime.now(timezone.utc).isoformat(),"locations":{}}
for k,url in urls.items():
    with urlopen(Request(url,headers={"User-Agent":"NNJava-Step37"}),timeout=45) as f:
        d=json.load(f)
    if isinstance(d,list):
        result=[x.get("id") or x.get("name") or x.get("tag_name") for x in d]
    else:
        result={"id":d.get("id"),"revision":d.get("sha"),"files":[x["rfilename"] for x in d.get("siblings",[])]}
    r["locations"][k]={"url":url,"result":result}
print(json.dumps(r,indent=2))
(here/"matched-search.json").write_text(json.dumps(r,indent=2)+"\n")
