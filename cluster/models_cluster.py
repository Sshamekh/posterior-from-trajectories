#!/usr/bin/env python
"""
Sequence encoder that can actually represent a time average.

The published encoder, ConditionalNF_LSTM_v2, conditions the flow on the LSTM's
FINAL hidden state:

    _, (h_n, _) = self.lstm(c);   c_embed = h_n[-1]

Every intermediate output is discarded.  A time-averaged statistic can therefore
reach the flow only if the recurrence learns to accumulate a running mean and
carry it undegraded to the last step, which is what recurrent networks are worst
at over long sequences.  The consequence is measurable and severe: on Lorenz-63
at 10 MTU the trajectory model scored R^2_sigma = -0.003 while a nine-number
summary of the SAME data scored 0.709, and at fixed window a 200-step sequence
scored worse than a 10-step one.  Both violate an inequality that must hold --
the trajectory contains its own summaries -- so they are encoder failures, not
statements about information.

This encoder pools across time and concatenates the pooled statistics with the
final state:

    out, (h_n, _) = lstm(c)
    c_embed = [ mean_t(out) | max_t(out) | h_n[-1] ]

Mean pooling makes a time average representable in one step rather than through
hundreds of recurrent updates; max pooling retains extrema, which carry the
amplitude information that standard deviations encode; the final state is kept
so the encoder is strictly more expressive than the published one rather than a
different trade.
"""
import torch
import torch.nn as nn
from nflows.flows import Flow
from nflows.distributions.normal import StandardNormal
from nflows.transforms import CompositeTransform, ReversePermutation
from nflows.transforms.autoregressive import MaskedAffineAutoregressiveTransform


class ConditionalNF_LSTM_pooled(nn.Module):
    def __init__(self, x_dim, cond_dim, n_time=1, hidden_dims=(64, 64),
                 n_flow_layers=4, lstm_hidden=80, lstm_layers=1,
                 pool=("mean", "max", "last")):
        super().__init__()
        self.x_dim, self.cond_dim, self.n_time = x_dim, cond_dim, n_time
        self.pool = tuple(pool)
        self.lstm = nn.LSTM(cond_dim, lstm_hidden, num_layers=lstm_layers,
                            batch_first=True)
        context_features = lstm_hidden * len(self.pool)
        self.context_features = context_features

        transforms = []
        for _ in range(n_flow_layers):
            transforms.append(ReversePermutation(features=x_dim))
            transforms.append(MaskedAffineAutoregressiveTransform(
                features=x_dim, hidden_features=hidden_dims[0],
                context_features=context_features))
        self.flow = Flow(CompositeTransform(transforms), StandardNormal([x_dim]), None)

    def _encode(self, c):
        if c.ndim == 2:
            c = c.unsqueeze(1)
        out, (h_n, _) = self.lstm(c)
        parts = []
        for p in self.pool:
            if p == "mean":
                parts.append(out.mean(1))
            elif p == "max":
                parts.append(out.max(1).values)
            elif p == "last":
                parts.append(h_n[-1])
            else:
                raise ValueError(f"unknown pooling: {p}")
        return torch.cat(parts, dim=1)

    def forward(self, x, c):
        return -self.flow.log_prob(inputs=x, context=self._encode(c)).mean()

    @torch.no_grad()
    def sample(self, c, n_samples=100, device=None):
        if device is None:
            device = next(self.parameters()).device
        c = c.to(device)
        if c.ndim == 2:
            c = c.unsqueeze(0)
        return self.flow.sample(n_samples, context=self._encode(c))
