"""Lightweight Transformer Encoder module for Network Intrusion Detection."""

from typing import Tuple, Union
import torch
import torch.nn as nn

from .config import ModelConfig


class LightweightTransformerEncoder(nn.Module):
    """Lightweight Transformer Encoder with projection and mean pooling.

    Projects temporal feature representations [B, T, 2 * H] to the Transformer
    embedding dimension [B, T, d_model], adds positional embeddings, applies
    Transformer Encoder layers, and pools the sequence across the temporal
    dimension T via mean pooling.

    Input Shape:
        x: torch.Tensor of shape [B, T, 2 * H]
           B = batch size
           T = sequence length
           2 * H = input feature dimension (2 * config.hidden_dim from BiGRU/Attention)

    Output Shape:
        pooled: torch.Tensor of shape [B, d_model]
                Aggregated representation across all timesteps T.
    """

    def __init__(self, config: ModelConfig) -> None:
        """Initialize LightweightTransformerEncoder.

        Args:
            config (ModelConfig): Model configuration containing hyperparameters.

        Raises:
            ValueError: If d_model is not divisible by nhead.
        """
        super().__init__()
        self.input_dim = 2 * config.hidden_dim
        self.d_model = config.d_model
        self.nhead = config.nhead
        self.num_layers = config.num_transformer_layers
        self.dim_feedforward = config.dim_feedforward
        self.dropout = config.transformer_dropout
        self.max_seq_len = max(config.seq_len, 512)

        if self.d_model % self.nhead != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead})"
            )

        # 1. Projection layer from Attention-BiGRU dim (2H) to Transformer dim (d_model)
        self.proj_to_d_model = nn.Linear(self.input_dim, self.d_model)

        # 2. Learnable Positional Embeddings
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, self.max_seq_len, self.d_model)
        )
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        # 3. Dropout after positional embedding
        self.pos_dropout = nn.Dropout(p=self.dropout)

        # 4. Lightweight Transformer Encoder Stack
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation="relu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=self.num_layers
        )

        # 5. Layer normalization before output pooling
        self.norm = nn.LayerNorm(self.d_model)

    def forward(
        self, x: torch.Tensor, return_sequence: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass for Transformer feature extraction and mean pooling.

        Args:
            x (torch.Tensor): Input sequence tensor of shape [B, T, 2 * H].
            return_sequence (bool): If True, returns (pooled, encoded_sequence).
                                   Default: False.

        Returns:
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
                - pooled (torch.Tensor): Mean-pooled representation of shape [B, d_model].
                - encoded (torch.Tensor, optional): Full encoded sequence of shape [B, T, d_model].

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
        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected feature dimension {self.input_dim} (2 * hidden_dim), "
                f"but got {x.shape[-1]} in input shape {list(x.shape)}"
            )

        seq_len = x.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Input sequence length {seq_len} exceeds max supported length {self.max_seq_len}"
            )

        # 1. Project to Transformer dimension: [B, T, 2H] -> [B, T, d_model]
        projected = self.proj_to_d_model(x)

        # 2. Add Positional Embeddings: [B, T, d_model] + [1, T, d_model] -> [B, T, d_model]
        projected = projected + self.pos_embedding[:, :seq_len, :]
        projected = self.pos_dropout(projected)

        # 3. Transformer Encoder processing: [B, T, d_model] -> [B, T, d_model]
        encoded = self.transformer_encoder(projected)
        encoded = self.norm(encoded)

        # 4. Temporal Mean Pooling over sequence length T (dim=1): [B, T, d_model] -> [B, d_model]
        pooled = encoded.mean(dim=1)

        if return_sequence:
            return pooled, encoded

        return pooled
