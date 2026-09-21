"""Bidirectional GRU feature extractor module for Network Intrusion Detection."""

from typing import Tuple
import torch
import torch.nn as nn

from .config import ModelConfig


class BiGRUFeatureExtractor(nn.Module):
    """Bidirectional GRU module with linear input projection.

    Projects input feature vectors of dimension F to a projection dimension,
    then processes the sequence through a bidirectional GRU.

    Input Shape:
        x: torch.Tensor of shape [B, T, F]
           B = batch size
           T = sequence length
           F = input feature dimension (config.input_dim)

    Output Shape:
        out: torch.Tensor of shape [B, T, 2 * H]
             2 * H = 2 * config.hidden_dim (forward + backward representations)
    """

    def __init__(self, config: ModelConfig) -> None:
        """Initialize BiGRUFeatureExtractor.

        Args:
            config (ModelConfig): Model configuration containing hyperparameters.
        """
        super().__init__()
        self.input_dim = config.input_dim
        self.proj_dim = config.proj_dim
        self.hidden_dim = config.hidden_dim
        self.num_layers = config.num_gru_layers

        # Input projection layer: [B, T, F] -> [B, T, proj_dim]
        self.input_projection = nn.Linear(self.input_dim, self.proj_dim)

        # Bidirectional GRU: [B, T, proj_dim] -> [B, T, 2 * hidden_dim]
        self.gru = nn.GRU(
            input_size=self.proj_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.gru_dropout if self.num_layers > 1 else 0.0,
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for BiGRU feature extraction.

        Args:
            x (torch.Tensor): Input tensor of shape [B, T, F].

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - gru_out (torch.Tensor): Output sequence of shape [B, T, 2 * H].
                - h_n (torch.Tensor): Final hidden state of shape [2 * num_layers, B, H].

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
        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected feature dimension {self.input_dim}, but got {x.shape[-1]} "
                f"in input shape {list(x.shape)}"
            )

        # 1. Project input: [B, T, F] -> [B, T, proj_dim]
        projected = self.input_projection(x)

        # 2. Process with BiGRU: [B, T, proj_dim] -> [B, T, 2 * hidden_dim]
        gru_out, h_n = self.gru(projected)

        return gru_out, h_n
