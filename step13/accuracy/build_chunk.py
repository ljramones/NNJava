"""Build paired native/NNJava one-row diagnostic; the sealed 512-row reference remains the acceptance target."""
from pathlib import Path
import subprocess,sys
here=Path(__file__).resolve().parent
cpfile=Path(sys.argv[1]); dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True,parents=True)
source=(here/'native_trace.cpp').read_text().replace('for(bool observed:{false,true})','for(bool observed:{false})')
start=source.index('    auto b=llama_batch_init(512,0,1)')
end=source.index('    llama_batch_free(b);',start)
source=source[:start]+'''    auto b=llama_batch_init(1,0,1); b.n_tokens=1;
    for(int i=0;i<=pos;i++){
        need(bool(std::getline(ids,line)),"missing input");auto k=line.find(',');
        need(k!=std::string::npos && std::stoi(line.substr(0,k))==i,"input order");b.token[0]=std::stoi(line.substr(k+1));
        b.pos[0]=i;b.n_seq_id[0]=1;b.seq_id[0][0]=0;b.logits[0]=true;
        need(llama_decode(context.get(),b)==0,"llama_decode");
        // Match the Java synchronous decode operation. Request full-vocabulary logits for every token.
        const auto * logits=llama_get_logits_ith(context.get(),0);need(logits,"logits");
        if(i==63||i==pos)bytes(out/("logits-"+std::to_string(i)+".f32"),logits,128256*4);
    }
'''+source[end:]
cpp=dest/'chunk.cpp';cpp.write_text(source)
subprocess.run(['clang++','-std=c++20','-O2','-I/opt/homebrew/include','-L/opt/homebrew/lib','-Wl,-rpath,/opt/homebrew/lib',cpp,'-lllama','-lggml','-lggml-base','-o',dest/'chunk'],check=True)
cp=cpfile.read_text().strip()
subprocess.run(['javac','--release','25','-cp',cp,'-d',dest,here/'ChunkCapture.java'],check=True)
(dest/'classpath.txt').write_text(str(dest)+':'+cp)
