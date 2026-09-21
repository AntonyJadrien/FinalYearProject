"""Model configuration module for Network Intrusion Detection."""

from dataclasses import dataclass, field
from typing import Dict


CLASS_MAPPING: Dict[int, str] = {
    0: "Normal",
    1: "DoS",
    2: "Probe",
    3: "R2L",
    4: "U2R",
}


@dataclass
class ModelConfig:
    """Configuration dataclass for IntrusionModel architecture.

    Attributes:
        input_dim (int): Number of input features F per timestep (from dataset).
        seq_len (int): Sequence length T (number of timesteps/packets/flows).
        proj_dim (int): Dimension of input projection before BiGRU. Default: 64.
        hidden_dim (int): Hidden dimension H of BiGRU per direction. Output will be 2*H. Default: 64.
        num_gru_layers (int): Number of stacked GRU layers. Default: 1.
        gru_dropout (float): Dropout probability between GRU layers. Default: 0.0.
        d_model (int): Transformer embedding dimension. Default: 64.
        nhead (int): Number of attention heads in Transformer. Default: 4.
        num_transformer_layers (int): Number of Transformer Encoder layers. Default: 1.
        dim_feedforward (int): Hidden dimension of Transformer feed-forward network. Default: 128.
        transformer_dropout (float): Dropout probability in Transformer layers. Default: 0.1.
        num_classes (int): Number of classification target classes. Default: 5.
        classifier_dropout (float): Dropout probability in classification head. Default: 0.2.
        class_mapping (Dict[int, str]): Mapping from class index to label string.
    """

    input_dim: int = 122
    seq_len: int = 10
    proj_dim: int = 64
    hidden_dim: int = 64
    num_gru_layers: int = 1
    gru_dropout: float = 0.0
    d_model: int = 64
    nhead: int = 4
    num_transformer_layers: int = 1
    dim_feedforward: int = 128
    transformer_dropout: float = 0.1
    num_classes: int = 5
    classifier_dropout: float = 0.2
    class_mapping: Dict[int, str] = field(default_factory=lambda: dict(CLASS_MAPPING))

    def __post_init__(self) -> None:
        """Validate configuration parameters."""
        if self.input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {self.input_dim}")
        if self.seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {self.seq_len}")
        if self.proj_dim <= 0:
            raise ValueError(f"proj_dim must be positive, got {self.proj_dim}")
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}")
        if self.num_gru_layers <= 0:
            raise ValueError(f"num_gru_layers must be positive, got {self.num_gru_layers}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.nhead <= 0:
            raise ValueError(f"nhead must be positive, got {self.nhead}")
        if self.d_model % self.nhead != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead})"
            )
        if self.num_transformer_layers <= 0:
            raise ValueError(
                f"num_transformer_layers must be positive, got {self.num_transformer_layers}"
            )
        if self.dim_feedforward <= 0:
            raise ValueError(
                f"dim_feedforward must be positive, got {self.dim_feedforward}"
            )
        if self.num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {self.num_classes}")
        if not (0.0 <= self.gru_dropout <= 1.0):
            raise ValueError(
                f"gru_dropout must be in [0.0, 1.0], got {self.gru_dropout}"
            )
        if not (0.0 <= self.transformer_dropout <= 1.0):
            raise ValueError(
                f"transformer_dropout must be in [0.0, 1.0], got {self.transformer_dropout}"
            )
        if not (0.0 <= self.classifier_dropout <= 1.0):
            raise ValueError(
                f"classifier_dropout must be in [0.0, 1.0], got {self.classifier_dropout}"
            )
