"""Selected MoGNet components for routing and single-dialogue fusion."""

import torch
from torch import nn
import torch.nn.functional as F


class SparseExperts(nn.Module):
    """Noisy Top-k routing with actual dispatch to selected expert rows only."""

    def __init__(self, input_dim, expert_dim, output_dim, count, top_k,
                 dropout=.15, scalar=False, noisy=True, temperature=1., balance_mode='sparse'):
        super().__init__()
        if not 1 <= top_k <= count:
            raise ValueError('Expert top_k must be between 1 and expert count')
        if not 0 < temperature < float('inf'):
            raise ValueError('Router temperature must be finite and positive')
        if balance_mode not in ('sparse', 'dense'):
            raise ValueError('Router balance_mode must be sparse or dense')
        self.count, self.top_k, self.noisy = count, top_k, noisy
        self.temperature, self.balance_mode = temperature, balance_mode
        self.gate = nn.Linear(input_dim, count)
        self.noise = nn.Linear(input_dim, count)
        nn.init.zeros_(self.noise.weight)
        nn.init.constant_(self.noise.bias, -2.)
        width = max(expert_dim // 2, 8) if scalar else expert_dim
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(expert_dim, width), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(width, output_dim), nn.Sigmoid() if scalar else nn.Identity())
            for _ in range(count)
        ])
        self.last_gate_probs = None
        self.last_expert_indices = None
        self.last_dispatch_counts = None

    def forward(self, routing_features, expert_features, gate_bias=None):
        logits = self.gate(routing_features)
        if gate_bias is not None:
            logits = logits + gate_bias
        if self.training and self.noisy:
            logits = logits + torch.randn_like(logits) * F.softplus(self.noise(routing_features))
        logits = logits / self.temperature
        values, indices = logits.topk(self.top_k, dim=-1)
        selected = values.softmax(-1)
        probabilities = torch.zeros_like(logits).scatter(1, indices, selected)
        self.last_gate_probs = probabilities.detach()
        self.last_expert_indices = indices.detach()
        output = expert_features.new_zeros(len(expert_features), self.experts[0][3].out_features)
        counts = []
        for i, expert in enumerate(self.experts):
            rows, slots = (indices == i).nonzero(as_tuple=True)
            counts.append(len(rows))
            if len(rows):
                messages = expert(expert_features[rows]) * selected[rows, slots, None]
                output = output.index_add(0, rows, messages)
        self.last_dispatch_counts = counts
        # The optional full-probability auxiliary loss gives unused routing
        # scores a gradient. Expert execution remains strictly Top-k above.
        importance = (logits.softmax(-1) if self.balance_mode == 'dense' else probabilities).sum(0)
        balance = importance.var(unbiased=False) / importance.mean().square().clamp_min(1e-9)
        return output, balance


class CrossViewAttention(nn.Module):
    def __init__(self, dim, heads, dropout, window=None, relative_time=False,
                 attention_dropout=None, output_dropout=None):
        super().__init__()
        if window is not None and (not isinstance(window, int) or window < 0):
            raise ValueError('Fusion attention window must be a nonnegative integer or None')
        attention_dropout = dropout if attention_dropout is None else attention_dropout
        output_dropout = dropout if output_dropout is None else output_dropout
        for name, probability in [('attention_dropout', attention_dropout),
                                  ('attention_output_dropout', output_dropout)]:
            if not 0 <= probability < 1:
                raise ValueError(name + ' must be in [0, 1)')
        self.attention = nn.MultiheadAttention(dim, heads, dropout=attention_dropout, batch_first=True)
        self.dropout = nn.Dropout(output_dropout)
        self.norm = nn.LayerNorm(dim)
        self.window = window
        self.relative_radius = window if window is not None else 16
        self.relative_time = nn.Embedding(2 * self.relative_radius + 1, heads) if relative_time else None
        if self.relative_time is not None:
            offsets = torch.arange(-self.relative_radius, self.relative_radius + 1, dtype=torch.float32)
            with torch.no_grad():
                self.relative_time.weight.copy_((-offsets.abs() / max(1, self.relative_radius))[:, None].expand(-1, heads))

    def forward(self, query, context):
        mask = None
        if self.window is not None or self.relative_time is not None:
            if len(query) != len(context):
                raise ValueError('Temporal cross-view fusion requires aligned node sets')
            utterance = torch.div(torch.arange(len(query), device=query.device), 3, rounding_mode='floor')
            delta = utterance[:, None] - utterance[None, :]
            if self.relative_time is not None:
                bucket = delta.clamp(-self.relative_radius, self.relative_radius) + self.relative_radius
                mask = self.relative_time(bucket).permute(2, 0, 1)
                if self.window is not None:
                    mask = mask.masked_fill(delta.abs()[None] > self.window, -torch.inf)
            elif self.window is not None:
                mask = delta.abs() > self.window
        message, _ = self.attention(query[None], context[None], context[None], attn_mask=mask, need_weights=False)
        return self.norm(query + self.dropout(message.squeeze(0)))


class BidirectionalFusion(nn.Module):
    """Fuse two aligned node sequences for one unpadded dialogue.

    Each utterance has three nodes in audio, visual, text order. Inputs are
    the initial representations [T, 3, D] and the two propagated views
    [3*T, D]. The output contains the pre-classifier features [T, 9*D].
    """

    def __init__(self, dim, heads, dropout=0., window=None, relative_time=False,
                 attention_dropout=None, output_dropout=None):
        super().__init__()
        self.dim = dim
        options = dict(window=window, relative_time=relative_time,
                       attention_dropout=attention_dropout, output_dropout=output_dropout)
        self.hyper_queries_graph = CrossViewAttention(dim, heads, dropout, **options)
        self.graph_queries_hyper = CrossViewAttention(dim, heads, dropout, **options)

    def forward(self, initial, graph, hyper):
        if initial.ndim != 3 or initial.shape[1:] != (3, self.dim) or not len(initial):
            raise ValueError("Expected nonempty initial features of shape [T, 3, D]")
        length = len(initial)
        if graph.shape != (3 * length, self.dim) or hyper.shape != graph.shape:
            raise ValueError("Both views must have shape [3*T, D] in the same node order")
        z1 = self.hyper_queries_graph(hyper, graph)
        z2 = self.graph_queries_hyper(graph, hyper)
        fused = torch.cat([z1, z2], -1).reshape(length, -1)
        return torch.cat([initial.reshape(length, -1), fused], -1)
