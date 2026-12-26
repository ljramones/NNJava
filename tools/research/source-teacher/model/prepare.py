"""Build and pin the offline model runner. CPU only."""
from pathlib import Path
import hashlib, json, os, subprocess, sys, zipfile
from datetime import datetime,timezone
from phase import P, R, JAVA, QUAL, CHECKPOINT, PACKAGES, sha,save
def cmd(args):return subprocess.check_output(args,text=True).strip()
def main():
    start=datetime.now(timezone.utc).isoformat()
    pins=json.loads((QUAL/'frozen.json').read_text())['pins'] if 'pins' in json.loads((QUAL/'frozen.json').read_text()) else next(v for v in json.loads((QUAL/'frozen.json').read_text()).values() if isinstance(v,dict) and str(PACKAGES[0]) in v)
    items={str(p):sha(p) for p in PACKAGES}
    assert all(pins[p]==v for p,v in items.items())
    modelhash=sha(CHECKPOINT);assert CHECKPOINT.name=='sha256-'+modelhash
    checkout=Path('/private/tmp/nnjava-step25-v2/checkout');mod=Path('nnjava-gguf-metal/src/main/java')
    src=list(sorted((checkout/mod).rglob('*.java')))
    for p in src:
        assert sha(p)==sha(QUAL/'repo'/p.relative_to(checkout))
        assert p.read_bytes()==subprocess.check_output(['git','-C',str(checkout),'show','470b5f1:'+str(p.relative_to(checkout))])
    cp=os.pathsep.join(map(str,PACKAGES))
    build=[str(JAVA.with_name('javac')),'--release','25','-cp',cp,'-d',str(P/'classes'),str(P/'Step26.java')]
    # Classes used by the active queue were already compiled with the same version.
    production=P/'classes'
    if not (production/'Step26.class').exists():
        production.mkdir(exist_ok=True);subprocess.run(build,check=True)
    generated=P/'rebuild';generated.mkdir(exist_ok=True);build[build.index(str(production))]=str(generated)
    subprocess.run(build,check=True)
    for f in generated.glob('*.class'):assert sha(f)==sha(P/'classes'/f.name)
    java=[str(JAVA),'-cp',os.pathsep.join([str(P/'classes'),cp]),'Step26','test']
    test=cmd(java)
    save(P/'runtime.json',dict(base=cmd(['git','-C',str(checkout),'rev-parse','470b5f1']),qualified_sources_tree=cmd(['git','-C',str(checkout),'rev-parse','470b5f1:nnjava-gguf-metal/src/main/java']),qualified_sources_sha256={str(p.relative_to(checkout)):sha(p) for p in src},fixed_model= str(CHECKPOINT),checkpoint_sha256=modelhash,checkpoint_bytes=CHECKPOINT.stat().st_size,jars=items,java=str(JAVA),java_version=subprocess.run([str(JAVA),'-version'],capture_output=True,text=True).stderr,build=build,compile_byte_equivalence=True,runner={f.name:sha(f) for f in [P/'Step26.java',P/'phase.py',*(P/'classes').glob('*.class')]},test=test,utc_prepare_start=start,utc_prepare_end=datetime.now(timezone.utc).isoformat()))
if __name__=='__main__':main()
