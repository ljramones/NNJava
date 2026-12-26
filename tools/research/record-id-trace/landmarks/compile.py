from pathlib import Path
import os, json, subprocess, hashlib
ROOT=Path(__file__).resolve().parent
S31=Path('/private/tmp/nnjava-step31')
PINS=json.loads((S31/'cold/pinned-runtime.json').read_text())
CP=[str(ROOT/'classes'),str(S31/'cold/classes'),*PINS['jars']]
CODE=Path('/private/tmp/step24-serving/repo/nnjava-gguf-metal/src/main/java/org/dynamisengine/nn/inference/llama31metal/MetalGraph.java')
def build():
    output=ROOT/'build';output.mkdir(exist_ok=True)
    (ROOT/'classes').mkdir(exist_ok=True)
    code=CODE.read_text()
    def amend(old,new):
        nonlocal code
        assert code.count(old)==1,old
        code=code.replace(old,new)
    old='            for (int i=0; i<layers.length; i++) layer(e, segments, i, count, i%2==0 ? x0 : x1, i%2==0 ? x1 : x0, ropeErrors, reconstruct);'
    amend(old,'''            Tap32.state(e, x0, 0);
            for (int i=0; i<layers.length; i++) {
                var out = i%2==0 ? x1 : x0;
                layer(e, segments, i, count, i%2==0 ? x0 : x1, out, ropeErrors, reconstruct);
                Tap32.state(e, out, i+1);
            }
            for (var target: Tap32.rows.entrySet()) {
                try (var row = x0.slice(2L * D * target.getValue(), 2L * D)) {
                    norms.encode(e, Norms.Kind.RMS, row, null, null, finalNorm, null, norm, Norms.Shape.of(1,D,epsilon));
                    Tap32.normalized(e, norm, target.getKey());
                }
            }''')
    amend('                for (int j=0; j<reads.length; j++) {','                Tap32.flush();\n                for (int j=0; j<reads.length; j++) {')
    (output/'MetalGraph.java').write_text(code)
    (ROOT/'source-pins.json').write_text(json.dumps(dict(graph_source=str(CODE),graph_sha256=hashlib.sha256(CODE.read_bytes()).hexdigest(),controller_shas={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('Tap32.java','Land32.java','compile.py')}),indent=2)+'\n')
    subprocess.run([str(Path(PINS['java']).with_name('javac')),'--release','25','-cp',os.pathsep.join(CP[1:]),'-d',str(ROOT/'classes'),str(output/'MetalGraph.java'),str(ROOT/'Land32.java'),str(ROOT/'Tap32.java')],check=True)
if __name__=='__main__':build()
