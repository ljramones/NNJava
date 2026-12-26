"""Compile a single-document reference capture from the sealed Step 12 native source."""
from pathlib import Path
import subprocess
import sys
old=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir(exist_ok=True,parents=True)
s=(old/'native.cpp').read_text()
anchor='for(auto doc:{"narrative","legal","technical"})'
assert s.count(anchor)==1
cpp=out/'fresh.cpp';cpp.write_text(s.replace(anchor,'for(auto doc:{"estuary"})'))
subprocess.run(['clang++','-std=c++17','-O2','-I'+str(old),'-I/opt/homebrew/include','-L/opt/homebrew/lib','-Wl,-rpath,/opt/homebrew/lib',cpp,'-lllama','-lggml','-lggml-base','-o',out/'fresh'],check=True)
