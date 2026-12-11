"""Replay small optimizer steps on CUDA without changing the minibatch objective."""
from __future__ import annotations

import torch


class CapturedStep:
    """Capture a fixed-size Adam step, padding only the final batch with zero weight.

    loss_builder(indices, mask) must use CUDA-resident constants exclusively.
    Model weights and Adam moments are restored after warmup/capture. Learning
    rate is a CUDA scalar tensor so plateau scheduling remains effective.
    """
    def __init__(self, model, optimizer, loss_builder, batch_size, device):
        self.ids = torch.arange(batch_size, device=device)
        self.mask = torch.ones(batch_size, device=device)
        self.batch_size = batch_size
        params = [p for p in model.parameters() if p.requires_grad]
        weights = [p.detach().clone() for p in params]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                loss_builder(self.ids, self.mask).backward()
        torch.cuda.current_stream().wait_stream(stream)
        for p in params:
            state = optimizer.state[p]
            if not state:
                state["step"] = torch.zeros((), dtype=torch.float32, device=device)
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
        moments = {p: {key: value.clone() for key, value in optimizer.state[p].items()}
                   for p in params}
        optimizer.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss = loss_builder(self.ids, self.mask)
            self.loss.backward()
            optimizer.step()
        with torch.no_grad():
            for p, weight in zip(params, weights):
                p.copy_(weight)
                for key, value in optimizer.state[p].items():
                    if isinstance(value, torch.Tensor):
                        value.copy_(moments[p][key])

    def __call__(self, ids):
        count = len(ids)
        self.ids[:count].copy_(ids)
        self.mask.fill_(1)
        if count != self.batch_size:
            self.ids[count:].zero_()
            self.mask[count:].zero_()
        self.graph.replay()
        return self.loss.detach()
