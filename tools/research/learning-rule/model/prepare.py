"""Verify exact Step 26 runtime artifacts, compile the adapter, and run CPU differentiation checks."""
import json, os, subprocess
from pathlib import Path
from phase import ROOT,V,BASE,CHECKPOINT,JAVA,JARS,GGUF_SHA,digest,save
def prepare():
    assert digest(CHECKPOINT)==GGUF_SHA
    for path,h in V['jars'].items():assert digest(path)==h
    classes=ROOT/'classes';classes.mkdir(exist_ok=True)
    cp=os.pathsep.join(JARS)
    javac=str(Path(JAVA).with_name('javac'))
    compile=[javac,'--release','25','-cp',cp,'-d',str(classes),str(ROOT/'Adapter.java'),str(ROOT/'Step28.java'),str(ROOT/'AdapterGradientTest.java')]
    subprocess.run(compile,check=True)
    output=subprocess.run([JAVA,'-cp',os.pathsep.join([str(classes),cp]),'Step28','test'],check=True,capture_output=True,text=True)
    gradient=subprocess.run([JAVA,'-cp',os.pathsep.join([str(classes),cp]),'AdapterGradientTest'],check=True,capture_output=True,text=True)
    save(ROOT/'runtime.json',dict(pinned_runtime_sha256=digest(BASE),checkpoint_sha256=GGUF_SHA,jars=V['jars'],java=V['java_version'],compile=compile,test=output.stdout,gradient=json.loads(gradient.stdout),source_sha256={p.name:digest(p) for p in (ROOT/'Adapter.java',ROOT/'Step28.java',ROOT/'phase.py',ROOT/'prepare.py')},class_sha256={p.name:digest(p) for p in sorted(classes.glob('*.class'))}))
    print(output.stdout)
if __name__=='__main__':prepare()
