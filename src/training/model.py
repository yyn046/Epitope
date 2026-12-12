import torch
from torch import nn


class LBEFuse(nn.Module):
    def __init__(self, dim, width, fusion, modality="both", evo_dim=None, attention_prenorm=True, *, inference=False):
        super().__init__()
        self.modality = modality
        self.esm_encoder = nn.Sequential(nn.Linear(dim, width), nn.LayerNorm(width), nn.GELU())
        self.evo_encoder = nn.Sequential(nn.Linear(evo_dim or dim, width), nn.LayerNorm(width), nn.GELU())
        self.gate = nn.Linear(width * 2, width) if fusion == "gate" else None
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.attention_pre_norm = nn.LayerNorm(width) if attention_prenorm else None
        self.classifier = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(),
                                        nn.Dropout(0.1), nn.Linear(width, width // 2),
                                        nn.GELU(), nn.Linear(width // 2, 1))

        self.esm_head = nn.Linear(width, 1)
        self.evo_head = nn.Linear(width, 1)
        if not inference:
            if __package__:
                from .improved_alignment import projection
            else:
                from improved_alignment import projection
            self.project_a = projection(width)
            self.project_b = projection(width)
        self.residual_gate=nn.Linear(width*2,1)
        nn.init.zeros_(self.residual_gate.weight)
        nn.init.constant_(self.residual_gate.bias,-2.)
        self.adaptive=False
        self.no_attention=False

    def forward(self, esm, evo):
        a, b = self.esm_encoder(esm), self.evo_encoder(evo)
        left, right = a, b
        if self.modality == "esm":
            right = torch.zeros_like(right)
        if self.modality == "evo":
            left = torch.zeros_like(left)
        if self.gate is not None:
            left_weight = self.gate(torch.cat((left, right), dim=1)).sigmoid()
            right_weight = self.gate(torch.cat((right, left), dim=1)).sigmoid()
            left, right = left * left_weight, right * right_weight
        tokens = torch.stack((left, right), dim=1)
        normalized = self.attention_pre_norm(tokens) if self.attention_pre_norm is not None else tokens
        attended = torch.zeros_like(tokens) if self.no_attention else self.attention(normalized, normalized, normalized, need_weights=False)[0]
        logits = self.classifier((tokens + attended).flatten(1)).squeeze(1)
        if self.adaptive:
            weight=self.residual_gate(torch.cat((a,b),dim=1)).sigmoid().squeeze(-1)
            logits=self.esm_head(a).squeeze(-1)+weight*logits
        return logits, a, b
