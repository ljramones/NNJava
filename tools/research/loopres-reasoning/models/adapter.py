"""Eager local Step 37 checkpoint interface. Both arms use the checkpoint's own thinking chat template."""
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / "reference"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import loopres  # registers the pinned author's model class, with the native PyTorch non-CUDA read

def available_arms():
    return ["qwen", "loopres"]

class Reference:
    def __init__(self, arm, device, dtype):
        if arm not in available_arms():
            raise ValueError(arm)
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        loc = Path(os.environ.get("STEP37_ASSETS", "/private/tmp/nnjava-step37-assets")) / arm
        self.tokenizer = AutoTokenizer.from_pretrained(str(loc), local_files_only=True)
        self.net, info = AutoModelForCausalLM.from_pretrained(
            str(loc), local_files_only=True, trust_remote_code=False, dtype=self.dtype,
            attn_implementation="eager", output_loading_info=True)
        self.load_info = {k: list(v) for k, v in info.items() if v}
        if self.load_info:
            raise RuntimeError(f"Unexpected checkpoint loading differences {self.load_info}")
        self.net.to(self.device).eval()
        ids = self.net.generation_config.eos_token_id
        self.stop_ids = set(ids if isinstance(ids, list) else [ids]) | {self.tokenizer.eos_token_id}
        self.stop_ids.discard(None)

    def render(self, user_text):
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True)
        return self.tokenizer.encode(rendered, add_special_tokens=False)

    def detokenize(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    @torch.inference_mode()
    def _forward(self, ids, cache):
        inputs = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.net(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits[0, -1], out.past_key_values

    def prefill(self, input_ids):
        return self._forward(input_ids, None)

    def decode(self, token, cache):
        return self._forward([token], cache)

def load(arm, device, dtype):
    return Reference(arm, device, dtype)
