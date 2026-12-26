"""Build this stand-alone reference with the local JDK, torch wheel and NNJava format sources."""
import argparse, json, os, platform, shutil, subprocess
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--out',required=True,type=Path);p.add_argument('--torch',required=True,type=Path,help='Installed torch package directory')
p.add_argument('--jackson',required=True,type=Path,help='Jackson core JAR for nnjava-formats')
p.add_argument('--jdk',type=Path)
args=p.parse_args()
if platform.system()!='Darwin':p.error('The research build currently targets macOS (CPU and MPS).')
base=Path(__file__).resolve().parent;out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
jdk=args.jdk or Path(subprocess.check_output(['/usr/libexec/java_home','-v','25'],text=True).strip())
torch=args.torch.resolve()
cmd=['clang++','-O2','-std=c++17','-dynamiclib','-I'+str(torch/'include'),'-I'+str(jdk/'include'),'-I'+str(jdk/'include/darwin'),
     '-L'+str(torch/'lib'),'-Wl,-rpath,'+str(torch/'lib'),str(base/'native/primitives.cpp'),'-ltorch_cpu','-lc10','-o',str(out/'libloomprimitives.dylib')]
subprocess.run(cmd,check=True)
classes=out/'classes';classes.mkdir(exist_ok=True)
formats=base.parents[2]/'nnjava-formats/src/main/java'
src=[f for d in (base/'src',formats) for f in d.rglob('*.java') if f.name!='module-info.java']
assert args.jackson.is_file() and formats.is_dir()
subprocess.run([jdk/'bin/javac','--release','25','-cp',args.jackson,'-d',classes,*src],check=True)
run=[str(jdk/'bin/java'),'--enable-native-access=ALL-UNNAMED','-Xmx2g','-Djava.library.path='+str(out),'-cp',str(args.jackson.resolve())+os.pathsep+str(classes)]
(out/'java.json').write_text(json.dumps(run)+'\n')
print(out/'java.json')
