"""Models package for federated intrusion detection."""

from .config import ModelConfig, CLASS_MAPPING
from .bigru import BiGRUFeatureExtractor
from .attention import TemporalAttention
from .transformer import LightweightTransformerEncoder
from .intrusion_model import IntrusionModel

__all__ = [
    "ModelConfig",
    "CLASS_MAPPING",
    "BiGRUFeatureExtractor",
    "TemporalAttention",
    "LightweightTransformerEncoder",
    "IntrusionModel",
]
