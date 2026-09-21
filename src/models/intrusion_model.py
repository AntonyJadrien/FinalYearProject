"""IntrusionModel: End-to-end architecture for Network Intrusion Detection."""

from typing import Optional
import torch
import torch.nn as nn

from .config import ModelConfig
from .bigru import BiGRUFeatureExtractor
from .attention import TemporalAttention
from .transformer import LightweightTransformerEncoder


class IntrusionModel(nn.Module):
    """Network Intrusion Detection Model.

    End-to-end architecture combining:
    1. Input Projection [B, T, F] -> [B, T, proj_dim]
    2. Bidirectional GRU (BiGRU) -> [B, T, 2 * H]
    3. Temporal Attention Reweighting (sequence-preserving) -> [B, T, 2 * H]
    4. Projection to Transformer Dimension -> [B, T, d_model]
    5. Lightweight Transformer Encoder -> [B, T, d_model]
    6. Temporal Mean Pooling -> [B, d_model]
    7. Multi-Class Classifier Head -> Raw Logits [B, num_classes] (e.g., [B, 5])

    Input Shape:
        x: torch.Tensor of shape [B, T, F]
           B = Batch size
           T = Sequence length / time steps
           F = Input feature dimension (config.input_dim)

    Output Shape:
        logits: torch.Tensor of shape [B, 5]
                Raw unnormalized logits for classes:
                0 = Normal, 1 = DoS, 2 = Probe, 3 = R2L, 4 = U2R
    """

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        """Initialize IntrusionModel.

        Args:
            config (Optional[ModelConfig]): Model configuration dataclass.
                                            If None, default ModelConfig() is used.
        """
        super().__init__()
        self.config = config if config is not None else ModelConfig()

        # 1. BiGRU Feature Extractor with Input Projection
        self.bigru = BiGRUFeatureExtractor(self.config)

        # 2. Temporal Attention Reweighting (preserves [B, T, 2H])
        self.attention = TemporalAttention(self.config)

        # 3. Lightweight Transformer Encoder with Projection and Mean Pooling
        self.transformer = LightweightTransformerEncoder(self.config)

        # 4. Multi-Class Classifier Head (producing raw logits, no internal softmax)
        clf_hidden = max(self.config.d_model // 2, self.config.num_classes)
        self.classifier = nn.Sequential(
            nn.Linear(self.config.d_model, clf_hidden),
            nn.ReLU(),
            nn.Dropout(p=self.config.classifier_dropout),
            nn.Linear(clf_hidden, self.config.num_classes),
        )

    @property
    def num_classes(self) -> int:
        """Return the number of target classes."""
        return self.config.num_classes

    @property
    def class_mapping(self) -> dict:
        """Return the class index to label mapping."""
        return self.config.class_mapping

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for intrusion detection classification.

        Args:
            x (torch.Tensor): Input tensor of shape [B, T, F].

        Returns:
            torch.Tensor: Raw logits of shape [B, num_classes] (e.g., [B, 5]).

        Raises:
            ValueError: If input tensor is not 3D or feature dimension F does not match config.
        """
        # Validate tensor rank
        if x.ndim != 3:
            raise ValueError(
                f"Expected 3D input tensor of shape [B, T, F], but got {x.ndim}D tensor "
                f"with shape {list(x.shape)}"
            )

        # Validate feature dimension F
        if x.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"Expected feature dimension {self.config.input_dim}, but got {x.shape[-1]} "
                f"in input shape {list(x.shape)}"
            )

        # 1. Input projection + BiGRU: [B, T, F] -> [B, T, 2 * hidden_dim]
        gru_out, _ = self.bigru(x)

        # 2. Temporal Attention Reweighting: [B, T, 2 * hidden_dim] -> [B, T, 2 * hidden_dim]
        reweighted = self.attention(gru_out)

        # 3. Transformer Projection + Encoder + Mean Pooling: [B, T, 2 * hidden_dim] -> [B, d_model]
        pooled = self.transformer(reweighted)

        # 4. Classifier Head: [B, d_model] -> [B, num_classes]
        logits = self.classifier(pooled)

        return logits
