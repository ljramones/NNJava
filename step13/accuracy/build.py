import argparse, subprocess, os
from pathlib import Path
HERE=Path(__file__).resolve().parent
root=HERE.parents[1]
def classpath(gpu):
    mv=Path('/private/tmp/dynamisgpu-step11-kernel-m2/org/dynamisengine')
    return os.pathsep.join(str(p) for p in [*(gpu/('dynamis-gpu-'+m)/'target/classes' for m in ('api','metal','primitives')), *(mv/('vectrix-'+m)/'4.0.0'/('vectrix-'+m+'-4.0.0.jar') for m in ('core','ml'))])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=Path,required=True);p.add_argument('--dest',type=Path,required=True);p.add_argument('--trace',action='store_true')
    a=p.parse_args();a.dest.mkdir(parents=True,exist_ok=True)
    main=root/'nnjava-gguf-metal/src/main/java'
    sources=sorted(main.rglob('*.java'))
    if a.trace:
        sources=[f for f in sources if f.name!='MetalGraph.java']+[HERE/'generated/MetalGraph.java',HERE/'Trace.java',HERE/'LayerCapture.java']
    cp=classpath(a.gpu)
    subprocess.run(['javac','--release','25','-cp',cp,'-d',a.dest,*sources,HERE/'PublicCapture.java'],check=True)
    (a.dest/'classpath.txt').write_text(str(a.dest)+os.pathsep+cp)
