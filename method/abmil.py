from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_mlp(in_dim: int, hidden_dims: list[int], out_dim: int, dropout: float) -> nn.Sequential:
    dims = [in_dim] + hidden_dims + [out_dim]
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class GatedAttention(nn.Module):
    """Gated attention pooling from Ilse et al. as used by ABMIL/MIL-Lab."""

    def __init__(self, embed_dim: int, attn_dim: int, dropout: float) -> None:
        super().__init__()
        self.attention_v = nn.Sequential(nn.Linear(embed_dim, attn_dim), nn.Tanh(), nn.Dropout(dropout))
        self.attention_u = nn.Sequential(nn.Linear(embed_dim, attn_dim), nn.Sigmoid(), nn.Dropout(dropout))
        self.attention_w = nn.Linear(attn_dim, 1)

    def forward(self, h: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        scores = self.attention_w(self.attention_v(h) * self.attention_u(h)).transpose(1, 2)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None, :], torch.finfo(scores.dtype).min)
        return F.softmax(scores, dim=-1)


class ABMIL(nn.Module):
    """Attention-based MIL aggregator with patch MLP, gated attention, and slide head."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        embed_dim: int = 512,
        attn_dim: int = 384,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.25,
        input_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # Paper (B.2): dropout 0.1 on the pre-extracted patch features and 0.25
        # after every feed-forward layer.
        self.input_dropout = nn.Dropout(input_dropout)
        self.patch_embed = make_mlp(in_dim, hidden_dims or [], embed_dim, dropout)
        self.global_attn = GatedAttention(embed_dim, attn_dim, dropout)
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def reset_attention(self) -> None:
        for module in self.global_attn.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_features(
        self, x: torch.Tensor, mask: torch.Tensor | None = None, return_attention: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.patch_embed(self.input_dropout(x))
        attention = self.global_attn(h, mask)
        slide_features = torch.bmm(attention, h).squeeze(1)
        return slide_features, attention.squeeze(1) if return_attention else None

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None, return_attention: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        slide_features, attention = self.forward_features(x, mask, return_attention)
        logits = self.classifier(slide_features)
        return logits, attention, slide_features


def transfer_backbone(source: ABMIL, target: ABMIL) -> None:
    target.patch_embed.load_state_dict(source.patch_embed.state_dict())
    target.global_attn.load_state_dict(source.global_attn.state_dict())
