"""Bidirectional GRU feature extractor module for Network Intrusion Detection."""

from typing import Tuple
import torch
import torch.nn as nn

from .config import ModelConfig


class BiGRUFeatureExtractor(nn.Module):
    """Bidirectional GRU using explicit forward and backward GRUs.

    This implementation avoids PyTorch's built-in bidirectional=True
    representation so that the model can be exported more reliably
    through the ONNX -> ezkl ZKP pipeline.

    Input:
        [B, T, F]

    Output:
        gru_out: [B, T, 2 * H]
        h_n: [2 * num_layers, B, H]
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.input_dim = config.input_dim
        self.proj_dim = config.proj_dim
        self.hidden_dim = config.hidden_dim
        self.num_layers = config.num_gru_layers

        # Input projection: [B, T, F] -> [B, T, proj_dim]
        self.input_projection = nn.Linear(
            self.input_dim,
            self.proj_dim,
        )

        # Explicit forward GRU
        self.forward_gru = nn.GRU(
            input_size=self.proj_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=config.gru_dropout if self.num_layers > 1 else 0.0,
        )

        # Explicit backward GRU
        self.backward_gru = nn.GRU(
            input_size=self.proj_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=config.gru_dropout if self.num_layers > 1 else 0.0,
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process input through explicit forward and backward GRUs."""

        if x.ndim != 3:
            raise ValueError(
                f"Expected 3D input tensor of shape [B, T, F], "
                f"but got {x.ndim}D tensor with shape {list(x.shape)}"
            )

        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected feature dimension {self.input_dim}, "
                f"but got {x.shape[-1]} in input shape {list(x.shape)}"
            )

        # Project input features
        projected = self.input_projection(x)

        # Forward direction
        forward_out, forward_h = self.forward_gru(projected)

        # Backward direction
        reversed_input = torch.flip(projected, dims=[1])

        backward_reversed, backward_h = self.backward_gru(
            reversed_input
        )

        # Restore original temporal order
        backward_out = torch.flip(
            backward_reversed,
            dims=[1],
        )

        # Concatenate forward + backward representations
        gru_out = torch.cat(
            [forward_out, backward_out],
            dim=-1,
        )

        # Match the conventional BiGRU hidden-state layout:
        # [forward layers, backward layers] -> [2 * layers, B, H]
        h_n = torch.cat(
            [forward_h, backward_h],
            dim=0,
        )

        return gru_out, h_n