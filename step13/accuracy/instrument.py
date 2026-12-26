"""Generate a probe-only MetalGraph from the current, pinned module. The ordinary arithmetic is unchanged."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
STOCK=HERE.parents[1]/'nnjava-gguf-metal/src/main/java/org/dynamisengine/nn/inference/llama31metal/MetalGraph.java'
s=STOCK.read_text()
def after(anchor,extra):
    global s
    if s.count(anchor)!=1:raise ValueError(anchor)
    s=s.replace(anchor,anchor+'\n'+extra)
def tap(anchor,buffer,role,width):
    after(anchor,f'        Trace.tap(e,{buffer},i,"{role}",{width},m);')
tap('norms.encode(e,Norms.Kind.RMS,in,null,null,b.n1,null,norm,Norms.Shape.of(m,D,epsilon));','norm','attn_norm', 'D')
for w,d in [('q','D'),('k','KD'),('v','KD')]:tap(f'project(e,norm,b.{w},{w},m,Epilogue.NONE,null,null);',w,'project-'+w.upper()+'cur',d)
for w,h,d in [('q','H','D'),('k','KV','KD')]:tap(f'rope.encode(e,{w},positions,ropeTable,freq,{w}r,Rope.Shape.of(m,{h},HD,Rope.Layout.INTERLEAVED));',w+'r','rope-'+w.upper()+'cur',d)
after('        project(e,tokenOutput,b.o,mid,m,Epilogue.NONE.withResidual(),null,in);','        Trace.tap(e,mid,i,"ffn_inp",D,m);')
s=s.replace('        project(e,tokenOutput,b.o,mid,m,Epilogue.NONE.withResidual(),null,in);','        Trace.tap(e,tokenOutput,i,"attention",D,m);\n        project(e,tokenOutput,b.o,mid,m,Epilogue.NONE.withResidual(),null,in);')
tap('norms.encode(e,Norms.Kind.RMS,mid,null,null,b.n2,null,norm,Norms.Shape.of(m,D,epsilon));','norm','ffn_norm','D')
tap('project(e,norm,b.up,up,m,Epilogue.NONE,null,null);','up','ffn_up','F')
after('        project(e,gate,b.down,out,m,Epilogue.NONE.withResidual(),null,mid);','        Trace.tap(e,out,i,"l_out",D,m);')
s=s.replace('        project(e,gate,b.down,out,m,Epilogue.NONE.withResidual(),null,mid);','        Trace.tap(e,gate,i,"ffn_swiglu",F,m);\n        project(e,gate,b.down,out,m,Epilogue.NONE.withResidual(),null,mid);')
after('            cache.reserve(e, seq, count);','            Trace.tap(e,x0,-1,"embd",D,count);')
after('                project(e, norm, head, logits, 1, Epilogue.NONE, null, null);','                Trace.one(e,norm,outputs[j],"result_norm",D);')
after('                await(submission);','                Trace.finish();')
out=HERE/'generated/MetalGraph.java';out.parent.mkdir(exist_ok=True);out.write_text(s)
