"""Single-modality models (WSI-only and RNA-only) for the required comparison.

Both reuse the baseline encoders unchanged and receive the same x=[rna, wsi]
input as the baseline, so the training script and settings stay identical.
"""

from torch import nn
from timm.models import register_model

from .baseline import AttentionPool


def make_rna_encoder(rna_embed_dim, embed_dim):
    """Same RNA MLP as the baseline."""
    layers = []
    for in_features in (rna_embed_dim, embed_dim):
        layers.extend([
            nn.Linear(in_features, embed_dim), nn.LayerNorm(embed_dim),
            nn.ReLU(), nn.Dropout(0.2),
        ])
    layers.append(nn.Linear(embed_dim, embed_dim))
    return nn.Sequential(*layers)


class WSIOnlyClassifier(nn.Module):
    """Baseline gated-attention pooling of the WSI patches, then a linear head. RNA is ignored."""

    def __init__(self, rna_embed_dim=None, wsi_embed_dim=768, embed_dim=768, num_classes=2, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.wsi_encoder = AttentionPool(wsi_embed_dim, embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def get_classifier(self):
        return self.head

    def forward(self, x):
        _, wsi = x  # x = [rna, wsi]; only the WSI bag [B, N, 768] is used
        return self.head(self.wsi_encoder(wsi))


class RNAOnlyClassifier(nn.Module):
    """Baseline RNA MLP encoder, then a linear head. WSI is ignored."""

    def __init__(self, rna_embed_dim, wsi_embed_dim=768, embed_dim=768, num_classes=2, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.rna_encoder = make_rna_encoder(rna_embed_dim, embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def get_classifier(self):
        return self.head

    def forward(self, x):
        rna, _ = x  # x = [rna, wsi]; only the RNA vector [B, D_RNA] is used
        return self.head(self.rna_encoder(rna))


def _clean(kwargs):
    # timm passes these metadata keys even though these models do not use them.
    for name in ("pretrained_cfg", "pretrained_cfg_overlay", "cache_dir"):
        kwargs.pop(name, None)
    return kwargs


@register_model
def wsi_only_classifier(pretrained=False, **kwargs):
    if pretrained:
        raise ValueError("No pretrained weights are supplied")
    return WSIOnlyClassifier(**_clean(kwargs))


@register_model
def rna_only_classifier(pretrained=False, **kwargs):
    if pretrained:
        raise ValueError("No pretrained weights are supplied")
    return RNAOnlyClassifier(**_clean(kwargs))
