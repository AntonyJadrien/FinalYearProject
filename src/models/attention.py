"""Temporal attention reweighting module for Network Intrusion Detection."""

from typing import Tuple, Union
import torch
import torch.nn as nn

from .config import ModelConfig


class TemporalAttention(nn.Module):
    """Temporal attention mechanism for sequence reweighting.

    Computes normalized attention weights along the sequence length dimension T
    and reweights the feature vectors at each timestep without reducing the
    sequence length, preserving [B, T, 2 * H] for downstream Transformer layers.

    Input Shape:
        x: torch.Tensor of shape [B, T, 2 * H]
           B = batch size
           T = sequence length
           2 * H = BiGRU output feature dimension (2 * config.hidden_dim)

    Output Shape:
        reweighted: torch.Tensor of shape [B, T, 2 * H]
                    Each timestep t is scaled by its attention weight alpha_t.
        attn_weights (optional): torch.Tensor of shape [B, T, 1]
    """

    def __init__(self, config: ModelConfig) -> None:
        """Initialize TemporalAttention.

        Args:
            config (ModelConfig): Model configuration containing hyperparameters.
        """
        super().__init__()
        self.feature_dim = 2 * config.hidden_dim
        self.attention_dim = config.hidden_dim

        # Scoring network: [B, T, 2H] -> [B, T, attention_dim] -> [B, T, 1]
        self.score_net = nn.Sequential(
            nn.Linear(self.feature_dim, self.attention_dim),
            nn.Tanh(),
            nn.Linear(self.attention_dim, 1, bias=False),
        )

    def forward(
        self, x: torch.Tensor, return_weights: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass for temporal attention reweighting.

        Args:
            x (torch.Tensor): Input sequence tensor of shape [B, T, 2 * H].
            return_weights (bool): Whether to return attention weights alongside
                                  the reweighted sequence. Default: False.

        Returns:
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
                - reweighted (torch.Tensor): Reweighted sequence of shape [B, T, 2 * H].
                - attn_weights (torch.Tensor, optional): Normalized attention weights of shape [B, T, 1].

        Raises:
            ValueError: If input tensor is not 3D or feature dimension does not match 2 * hidden_dim.
        """
        # Validate tensor rank
        if x.ndim != 3:
            raise ValueError(
                f"Expected 3D input tensor of shape [B, T, 2H], but got {x.ndim}D tensor "
                f"with shape {list(x.shape)}"
            )

        # Validate feature dimension (2 * hidden_dim)
        if x.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Expected feature dimension {self.feature_dim} (2 * hidden_dim), "
                f"but got {x.shape[-1]} in input shape {list(x.shape)}"
            )

        # 1. Compute raw attention scores: [B, T, 1]
        scores = self.score_net(x)

        # 2. Compute softmax normalized weights across time dimension T: [B, T, 1]
        attn_weights = torch.softmax(scores, dim=1)

        # 3. Reweight input sequence via broadcasting: [B, T, 2H] * [B, T, 1] -> [B, T, 2H]
        reweighted = x * attn_weights

        if return_weights:
            return reweighted, attn_weights

        return reweighted
