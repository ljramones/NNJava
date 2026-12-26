import torch
from torch import nn


def loopres_read(
    sources: list[tuple[torch.Tensor, torch.Tensor]], loop_key: torch.Tensor, content_key: torch.Tensor, norm: nn.Module
) -> torch.Tensor:
    """The weighted average of `sources`, each a `[..., hidden]` tensor paired with its `[hidden]` static key; a
    source's softmax logit is `static_key . loop_key + content_key . norm(tensor)`, in float32."""
    tensors = [tensor for tensor, _ in sources]
    bias = torch.stack([static_key for _, static_key in sources]).float() @ loop_key.float()
    # The norm's weight folds into the content key: norm(s) @ c = (s @ (weight * c)) * rsqrt(mean(s^2) + eps).
    key = norm.weight.float() * content_key.float()
    eps = norm.variance_epsilon
    if tensors[0].is_cuda:
        raise RuntimeError("Use the upstream Triton code for CUDA")
    logits = torch.stack(
        [(tensor.float() @ key) * torch.rsqrt(tensor.float().pow(2).mean(-1) + eps) for tensor in tensors]
    )
    weights = (logits + bias.view(-1, *[1] * (logits.dim() - 1))).softmax(0)
    return sum(weight.unsqueeze(-1) * tensor.float() for weight, tensor in zip(weights, tensors)).to(tensors[0].dtype)
