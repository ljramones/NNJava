"""Compile the isolated Step 14 client and its diagnostic before acquiring the device."""
from pathlib import Path
from hashlib import sha256
import argparse,json,subprocess,sys

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'step13-context'
PKG=Path('org/dynamisengine/nn/inference/llama31metal')
ROOT=HERE.parents[1]
def call(*argv):
    subprocess.run(list(map(str,argv)),check=True)
def replace(s,a,b):
    if s.count(a)!=1:raise ValueError('Unexpected source around '+a)
    return s.replace(a,b)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--step13-build',type=Path,default=Path('/private/tmp/step13-20261128/context/build'));a=p.parse_args()
    d=a.out.resolve();d.mkdir(parents=True,exist_ok=False)
    old=json.loads((a.step13_build/'build.json').read_text())
    actual=subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD:nnjava-gguf-metal/src/main/java'],text=True).strip()
    if actual!=old['source_tree']:raise ValueError('Rebuild Step 13 public class root for current source')
    cp=old['cp'].split(':',1)[1]
    if sha256(Path(cp.split(':')[0]).read_bytes()).hexdigest()!=old['public_sha256']:raise ValueError('Public jar digest mismatch')
    classes=d/'client';classes.mkdir()
    call('javac','--release','25','-cp',cp,'-d',classes,HERE/'Resident14.java',HERE/'Phase14.java')
    manifest=d/'manifest';manifest.write_text('Manifest-Version: 1.0\nPremain-Class: org.dynamisengine.nn.inference.llama31metal.Phase14\nCan-Redefine-Classes: true\n\n')
    call('jar','cfm',d/'agent.jar',manifest,'-C',classes,PKG/'Phase14.class')
    graph=(ROOT/'nnjava-gguf-metal/src/main/java'/PKG/'MetalGraph.java').read_text()
    graph=replace(graph,'        int start = seq.tokens();','        Phase14.mark(0);\n        int start = seq.tokens();')
    graph=replace(graph,'        try (var e = device.encoder()) {\n            try (var dst','        Phase14.mark(1);\n        try (var e = device.encoder()) {\n            try (var dst')
    graph=replace(graph,'            cache.reserve(e, seq, count);','            cache.reserve(e, seq, count);\n            Phase14.mark(2);')
    graph=replace(graph,'            try (var submission = device.queue().submit(e)) {\n                await(submission);','            Phase14.mark(3);\n            try (var submission = device.queue().submit(e)) {\n                Phase14.mark(4);\n                await(submission);\n                Phase14.mark(5);\n                Phase14.gpu(submission);')
    graph=replace(graph,'            }\n        }\n        return result;','                Phase14.mark(6);\n            }\n        }\n        Phase14.mark(7);\n        return result;')
    shadow=d/'src/MetalGraph.java';shadow.parent.mkdir();shadow.write_text(graph);diag=d/'diag';diag.mkdir()
    cp=str(classes)+':'+cp;call('javac','--release','25','-cp',cp,'-d',diag,shadow)
    src=(PREV/'capture.cpp').read_text()
    src=replace(src,'if (request=="capture" && (i==0 || i==63 || i==64 || i==127)) {','if (request=="capture") {')
    native=d/'native.cpp';native.write_text(src)
    call('clang++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-I/opt/homebrew/include','-L/opt/homebrew/lib','-Wl,-rpath,/opt/homebrew/lib',native,'-lllama','-lggml','-lggml-base','-o',d/'native')
    result=dict(old,cp=cp,diagnostic=str(diag/PKG/'MetalGraph.class'),native_sha256=sha256((d/'native').read_bytes()).hexdigest(),source_tree=actual,production_main='559b2bfa84f354c9bc6b46ad54bad428f11d7e4b')
    (d/'build.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
