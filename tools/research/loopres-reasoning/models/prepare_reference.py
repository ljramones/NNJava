"""Vendor the pin. Keep the unmodified mathematical path and omit CUDA-only Triton definitions on Apple."""
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
repo = Path(sys.argv[1])
revision = "3e94a59d648ebb54007cd8d7da10e1d3a539c715"
package = here / "reference/loopres"
package.mkdir(parents=True, exist_ok=True)
def original(name):
    return subprocess.check_output(["git", "-C", str(repo), "show", revision + ":" + name])
for name in ["__init__.py", "model.py"]:
    (package / name).write_bytes(original("loopres/" + name))
(package.parent / "LICENSE").write_bytes(original("LICENSE"))
for src, dest in [("loopres/kernels.py", "kernels.py.txt"), ("configs/sft.yaml", "sft.yaml"),
                  ("configs/loopres.yaml", "loopres.yaml"), ("pyproject.toml", "pyproject.toml.txt"),
                  ("README.md", "author-README.md")]:
    (here/"upstream"/dest).write_bytes(original(src))
code = original("loopres/kernels.py").decode()
kernel = code[code.index("def loopres_read("):]
begin = kernel.index("    if tensors[0].is_cuda:")
end = kernel.index("    logits = torch.stack(", begin)
kernel = (kernel[:begin] + '    if tensors[0].is_cuda:\n        raise RuntimeError("Use the upstream Triton code for CUDA")\n' + kernel[end:])
(package/"kernels.py").write_text("import torch\nfrom torch import nn\n\n\n"+kernel)
