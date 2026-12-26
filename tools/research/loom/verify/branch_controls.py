"""Independent authors' CPU forward on the exact Java branch schedules."""
import numpy as np
import torch
from transformers import AutoModelForCausalLM

def run(model_path, ids, target):
    torch.set_num_threads(8)
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,trust_remote_code=True,
                                               dtype=torch.bfloat16).eval()
    def hidden(tokens,state=None):
        return model.model(input_ids=torch.tensor([tokens]),use_cache=True,past_key_values=state)
    def prefix():
        first=hidden(ids[:1]);return hidden(ids[1:3],first.past_key_values).past_key_values
    def output(name,y,rows):
        logits=model.compute_logits(y.last_hidden_state[:,rows,:])[0].float().cpu().numpy()
        np.asarray(logits,dtype='<f4').tofile(target/('author-matched-'+name+'.f32'))
    with torch.inference_mode():
        main=hidden(ids[3:5],prefix())
        output('chunk',main,[0,1])
        output('parent_after_fork',hidden(ids[5:6],main.past_key_values),[0])
        alternative=hidden([ids[3],ids[5]],prefix())
        output('fork',alternative,[1])
