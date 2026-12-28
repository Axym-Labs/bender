"""Shared optimizer, discriminator update and CUDA graph for vision training."""

import torch
from torch.nn import functional as F


def channels(module):
    return module.to("cuda", memory_format=torch.channels_last)


def optimizers(parameters, critic, lr, dlr):
    model = torch.optim.AdamW(
        parameters,
        lr=lr,
        weight_decay=0.03,
        betas=(0.9, 0.95),
        fused=True,
        capturable=True,
    )
    discriminator = torch.optim.Adam(
        critic.parameters(), lr=dlr, betas=(0.0, 0.99), fused=True, capturable=True
    )
    return model, discriminator


def adversarial_step(critic, optimizer, target, pred):
    """Update the critic on detached images, then backpropagate through it to the decoder."""
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = critic(
            torch.cat([target, pred.detach()]).contiguous(
                memory_format=torch.channels_last
            )
        )
        real, fake = logits.chunk(2)
        dl = (
            F.softplus(-real).mean()
            + F.softplus(fake).mean()
            + 0.01 * logits.square().mean()
        )
    dl.backward()
    optimizer.step()
    critic.requires_grad_(False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        gl = F.softplus(
            -critic(pred.contiguous(memory_format=torch.channels_last))
        ).mean()
    critic.requires_grad_(True)
    return dl, gl


def capture_step(step, *, warmup=None):
    """Run five optimizer steps on a side stream before graph capture."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            if warmup is not None:
                warmup()
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        log = step()
    return graph, log
