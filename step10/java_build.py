"""Compile the NNJava real-checkpoint experiment against an already built DynamisGPU checkout."""
import argparse
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

HOME = Path(__file__).resolve().parent
DEFAULT_M2 = Path.home()/".m2/repository"


def classpath(gpu, classes, m2=DEFAULT_M2):
    props = ET.parse(gpu/"pom.xml").find("{*}properties")
    version = props.findtext("{*}vectrix.version")
    cp = [classes] + [gpu/f"dynamis-gpu-{m}/target/classes" for m in ("api","metal","primitives")]
    for lib in ("ml","core"):
        artifact = "vectrix-"+lib
        cp.append(m2/"org/dynamisengine"/artifact/version/(artifact+"-"+version+".jar"))
    for path in cp:
        if not path.exists():
            raise ValueError(f"Missing compiled dependency {path}")
    return os.pathsep.join(map(str,cp))


def build(gpu, classes):
    classes.mkdir(parents=True,exist_ok=True)
    cp=classpath(gpu,classes)
    sources=sorted((HOME/"src").rglob("*.java"))
    subprocess.run(["javac","--release","25","-cp",cp,"-d",str(classes),*map(str,sources)],check=True)
    return cp


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu",type=Path)
    parser.add_argument("classes",type=Path)
    args=parser.parse_args()
    print(build(args.gpu.resolve(),args.classes.resolve()))
