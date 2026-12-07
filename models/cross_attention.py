"""Modified multimodal model: RNA-guided (cross-modal) gated attention pooling of the WSI patches.

Only one component changes with respect to the supplied baseline: the input of the sigmoid
gate in the attention scorer. In the baseline both gates read the patch, so the patch scores
never depend on the RNA. Here the sigmoid gate reads the patient's RNA embedding, so it acts
as a patient-specific query over tanh-bounded patch keys. All layers and the parameter count
are the baseline ones (7,039,491); scores stay bounded as in the baseline.
"""

import torch
from timm.models import register_model

from .baseline import BaselineClassifier


class CrossModalAttentionClassifier(BaselineClassifier):

    def forward(self, x):
        """x = [rna, wsi] with shapes [B, D_RNA] and [B, N, 768]; returns logits [B, 2]."""
        rna, wsi = x
        rna_embedding = self.rna_encoder(rna)                                   # [B, D]
        pool = self.wsi_encoder
        patches = pool.project(wsi)                                             # [B, N, D], baseline projection
        keys = pool.tanh_gate(patches)                                          # [B, N, D], from each patch, in (-1, 1)
        query = pool.sigmoid_gate(rna_embedding).unsqueeze(1)                   # [B, 1, D], from the RNA, in (0, 1)
        weights = pool.score(keys * query).softmax(dim=1)                       # [B, N, 1], sums to one over patches
        wsi_embedding = torch.bmm(weights.transpose(1, 2), patches).squeeze(1)  # [B, D], RNA-guided weighted mean
        return self.head(torch.cat([wsi_embedding, rna_embedding], dim=-1))


@register_model
def cross_attention_classifier(pretrained=False, **kwargs):
    if pretrained:
        raise ValueError("No pretrained weights are supplied")
    # timm passes these metadata keys even though this model does not use them.
    for name in ("pretrained_cfg", "pretrained_cfg_overlay", "cache_dir"):
        kwargs.pop(name, None)
    return CrossModalAttentionClassifier(**kwargs)