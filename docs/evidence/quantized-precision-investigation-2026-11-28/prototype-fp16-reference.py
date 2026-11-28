import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'tools/pretrained'))
import generate_benchmark_reference as benchmark
import generate_gguf_fixture as fixture
from transformers.models.llama import modeling_llama
original_attention=modeling_llama.eager_attention_forward
original_writer=benchmark.write_reference

def write(model,tokenizer,manifest,versions,output,lengths,new_tokens,torch,weights=None):
    def rounded(module,query,key,value,*args,**kwargs):
        return original_attention(module,query.half().float(),key.half().float(),value.half().float(),*args,**kwargs)
    modeling_llama.eager_attention_forward=rounded
    original_writer(model,tokenizer,manifest,versions,output,lengths,new_tokens,torch,weights)

benchmark.write_reference=write
sys.argv=['generate_gguf_fixture.py','--model','/private/tmp/nnjava-smollm2-validation','--output','/private/tmp/nnjava-fp16-reference-diagnostic-2026-11-28','--benchmark-reference','--prompt-lengths','512','--new-tokens','40']
fixture.main()
