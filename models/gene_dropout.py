"""Modified multimodal model: gene dropout on the RNA input.

Only one component changes with respect to the supplied baseline: during training,
a random 30% of the RNA genes of each patient are hidden (set to 0) before the
baseline RNA encoder, so the encoder cannot rely on a few genes. The kept genes are
scaled by 1/0.7 (standard dropout), so the average input size stays the same. At
validation and test time all genes are used. Dropout has no parameters, so the model
is exactly the baseline (7,039,491 parameters).
"""

from torch import nn
from timm.models import register_model

from .baseline import BaselineClassifier


class GeneDropoutClassifier(BaselineClassifier):

    def __init__(self, rna_embed_dim, wsi_embed_dim=768, embed_dim=768, num_classes=2,
                 fusion="concat", gene_dropout=0.3):
        super().__init__(rna_embed_dim, wsi_embed_dim, embed_dim, num_classes, fusion)
        self.gene_dropout = nn.Dropout(gene_dropout)

    def forward(self, x):
        """x = [rna, wsi] with shapes [B, D_RNA] and [B, N, 768]; returns logits [B, 2]."""
        rna, wsi = x
        rna = self.gene_dropout(rna)  # active only in training; validation/test see all genes
        return super().forward([rna, wsi])


@register_model
def gene_dropout_classifier(pretrained=False, **kwargs):
    if pretrained:
        raise ValueError("No pretrained weights are supplied")
    # timm passes these metadata keys even though this model does not use them.
    for name in ("pretrained_cfg", "pretrained_cfg_overlay", "cache_dir"):
        kwargs.pop(name, None)
    return GeneDropoutClassifier(**kwargs)
