"""Register and export the classifiers for timm model creation."""

from .baseline import BaselineClassifier, baseline_classifier
from .single_modality import RNAOnlyClassifier, WSIOnlyClassifier, rna_only_classifier, wsi_only_classifier
from .cross_attention import CrossModalAttentionClassifier, cross_attention_classifier
from .gene_dropout import GeneDropoutClassifier, gene_dropout_classifier

__all__ = [
    "BaselineClassifier", "baseline_classifier",
    "WSIOnlyClassifier", "wsi_only_classifier",
    "RNAOnlyClassifier", "rna_only_classifier",
    "CrossModalAttentionClassifier", "cross_attention_classifier",
    "GeneDropoutClassifier", "gene_dropout_classifier",
]
