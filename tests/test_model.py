"""Unit tests for Network Intrusion Detection Model architecture."""

import os
import tempfile
import unittest
import numpy as np
import onnx
import torch
import torch.nn as nn

try:
    import onnxruntime as ort
    HAS_ONNXRUNTIME = True
except ImportError:
    HAS_ONNXRUNTIME = False

from src.models.config import ModelConfig, CLASS_MAPPING
from src.models.bigru import BiGRUFeatureExtractor
from src.models.attention import TemporalAttention
from src.models.transformer import LightweightTransformerEncoder
from src.models.intrusion_model import IntrusionModel


class TestModelConfig(unittest.TestCase):
    """Test suite for ModelConfig validation and defaults."""

    def test_default_config(self) -> None:
        """Test default config parameters."""
        config = ModelConfig()
        self.assertEqual(config.input_dim, 122)
        self.assertEqual(config.seq_len, 10)
        self.assertEqual(config.proj_dim, 64)
        self.assertEqual(config.hidden_dim, 64)
        self.assertEqual(config.d_model, 64)
        self.assertEqual(config.nhead, 4)
        self.assertEqual(config.num_classes, 5)
        self.assertEqual(config.class_mapping, CLASS_MAPPING)

    def test_custom_valid_config(self) -> None:
        """Test custom valid config parameters."""
        config = ModelConfig(
            input_dim=78,
            seq_len=20,
            proj_dim=128,
            hidden_dim=128,
            d_model=128,
            nhead=8,
            num_classes=5,
        )
        self.assertEqual(config.input_dim, 78)
        self.assertEqual(config.d_model, 128)
        self.assertEqual(config.nhead, 8)

    def test_invalid_d_model_nhead_divisibility(self) -> None:
        """Test validation error when d_model is not divisible by nhead."""
        with self.assertRaises(ValueError):
            ModelConfig(d_model=65, nhead=4)

    def test_invalid_dimensions(self) -> None:
        """Test validation error on non-positive dimensions."""
        with self.assertRaises(ValueError):
            ModelConfig(input_dim=0)
        with self.assertRaises(ValueError):
            ModelConfig(seq_len=-5)
        with self.assertRaises(ValueError):
            ModelConfig(hidden_dim=0)
        with self.assertRaises(ValueError):
            ModelConfig(num_classes=0)

    def test_invalid_dropout_ranges(self) -> None:
        """Test validation error when dropouts are outside [0, 1]."""
        with self.assertRaises(ValueError):
            ModelConfig(transformer_dropout=1.5)
        with self.assertRaises(ValueError):
            ModelConfig(classifier_dropout=-0.1)


class TestBiGRUFeatureExtractor(unittest.TestCase):
    """Test suite for BiGRUFeatureExtractor module."""

    def setUp(self) -> None:
        self.config = ModelConfig(input_dim=41, seq_len=10, proj_dim=64, hidden_dim=32)
        self.module = BiGRUFeatureExtractor(self.config)

    def test_forward_output_shape(self) -> None:
        """Test BiGRU output tensor shape [B, T, 2 * H]."""
        batch_size = 16
        seq_len = 10
        x = torch.randn(batch_size, seq_len, self.config.input_dim)
        gru_out, h_n = self.module(x)

        expected_shape = (batch_size, seq_len, 2 * self.config.hidden_dim)
        self.assertEqual(gru_out.shape, expected_shape)
        self.assertEqual(
            h_n.shape,
            (2 * self.config.num_gru_layers, batch_size, self.config.hidden_dim),
        )

    def test_invalid_input_rank(self) -> None:
        """Test that non-3D inputs raise ValueError."""
        # 2D input
        x_2d = torch.randn(16, self.config.input_dim)
        with self.assertRaises(ValueError):
            self.module(x_2d)

        # 4D input
        x_4d = torch.randn(16, 5, 10, self.config.input_dim)
        with self.assertRaises(ValueError):
            self.module(x_4d)

    def test_invalid_feature_dimension(self) -> None:
        """Test that mismatched feature dimension F raises ValueError."""
        x_wrong_f = torch.randn(16, 10, 50)  # config expects 41
        with self.assertRaises(ValueError):
            self.module(x_wrong_f)


class TestTemporalAttention(unittest.TestCase):
    """Test suite for TemporalAttention module."""

    def setUp(self) -> None:
        self.config = ModelConfig(hidden_dim=32)
        self.module = TemporalAttention(self.config)

    def test_forward_shape_and_sequence_preservation(self) -> None:
        """Test sequence reweighting preserves [B, T, 2 * H]."""
        batch_size = 8
        seq_len = 12
        feature_dim = 2 * self.config.hidden_dim
        x = torch.randn(batch_size, seq_len, feature_dim)

        reweighted = self.module(x)
        self.assertEqual(reweighted.shape, (batch_size, seq_len, feature_dim))

    def test_attention_weights_sum_to_one(self) -> None:
        """Test attention weights sum to 1 along the temporal dimension."""
        batch_size = 4
        seq_len = 8
        feature_dim = 2 * self.config.hidden_dim
        x = torch.randn(batch_size, seq_len, feature_dim)

        reweighted, weights = self.module(x, return_weights=True)
        self.assertEqual(weights.shape, (batch_size, seq_len, 1))

        # Sum along sequence dimension T (dim=1) should equal 1.0 for each sample
        weight_sums = weights.sum(dim=1)
        self.assertTrue(
            torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5)
        )

    def test_invalid_inputs(self) -> None:
        """Test invalid rank and feature dimensions raise ValueError."""
        with self.assertRaises(ValueError):
            self.module(torch.randn(8, 64))  # 2D

        with self.assertRaises(ValueError):
            self.module(torch.randn(8, 10, 99))  # Wrong feature dim


class TestLightweightTransformerEncoder(unittest.TestCase):
    """Test suite for LightweightTransformerEncoder module."""

    def setUp(self) -> None:
        self.config = ModelConfig(
            hidden_dim=32,
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            num_transformer_layers=2,
        )
        self.module = LightweightTransformerEncoder(self.config)

    def test_forward_and_mean_pooling_shape(self) -> None:
        """Test projection, transformer encoding, and mean pooling [B, d_model]."""
        batch_size = 16
        seq_len = 10
        feature_dim = 2 * self.config.hidden_dim
        x = torch.randn(batch_size, seq_len, feature_dim)

        pooled = self.module(x)
        self.assertEqual(pooled.shape, (batch_size, self.config.d_model))

    def test_return_sequence_option(self) -> None:
        """Test returning both pooled representation and encoded sequence."""
        batch_size = 4
        seq_len = 10
        x = torch.randn(batch_size, seq_len, 2 * self.config.hidden_dim)

        pooled, encoded = self.module(x, return_sequence=True)
        self.assertEqual(pooled.shape, (batch_size, self.config.d_model))
        self.assertEqual(encoded.shape, (batch_size, seq_len, self.config.d_model))

    def test_invalid_d_model_divisibility(self) -> None:
        """Test initialization error when d_model is not divisible by nhead."""
        bad_config = ModelConfig(d_model=64, nhead=4)
        bad_config.d_model = 65  # Force invalid after post_init bypass
        with self.assertRaises(ValueError):
            LightweightTransformerEncoder(bad_config)


class TestIntrusionModel(unittest.TestCase):
    """Test suite for complete IntrusionModel architecture."""

    def setUp(self) -> None:
        self.config = ModelConfig(
            input_dim=41,
            seq_len=10,
            proj_dim=64,
            hidden_dim=32,
            d_model=64,
            nhead=4,
            num_transformer_layers=1,
            dim_feedforward=128,
            num_classes=5,
        )
        self.model = IntrusionModel(self.config)

    def test_forward_output_logits_shape(self) -> None:
        """Test forward pass produces raw logits of shape [B, 5]."""
        for batch_size in [1, 8, 32, 64]:
            x = torch.randn(batch_size, self.config.seq_len, self.config.input_dim)
            logits = self.model(x)
            self.assertEqual(logits.shape, (batch_size, 5))

    def test_class_mapping_and_properties(self) -> None:
        """Test class count and class mapping dictionary."""
        self.assertEqual(self.model.num_classes, 5)
        self.assertEqual(self.model.class_mapping[0], "Normal")
        self.assertEqual(self.model.class_mapping[1], "DoS")
        self.assertEqual(self.model.class_mapping[2], "Probe")
        self.assertEqual(self.model.class_mapping[3], "R2L")
        self.assertEqual(self.model.class_mapping[4], "U2R")

    def test_gradient_backpropagation(self) -> None:
        """Test that loss backpropagates and gradients are computed for all trainable weights."""
        self.model.train()
        batch_size = 16
        x = torch.randn(batch_size, self.config.seq_len, self.config.input_dim)
        targets = torch.randint(0, 5, (batch_size,))

        criterion = nn.CrossEntropyLoss()
        logits = self.model(x)
        loss = criterion(logits, targets)
        loss.backward()

        # Verify all parameters with requires_grad have non-None gradients
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(
                    param.grad, f"Parameter {name} has None gradient after backward"
                )

    def test_state_dict_serialization_compatibility(self) -> None:
        """Test state_dict saving and loading reproduces identical outputs."""
        self.model.eval()
        x = torch.randn(4, self.config.seq_len, self.config.input_dim)
        with torch.no_grad():
            orig_output = self.model(x)

        # Clone and load state dict
        new_model = IntrusionModel(self.config)
        new_model.load_state_dict(self.model.state_dict())
        new_model.eval()

        with torch.no_grad():
            new_output = new_model(x)

        self.assertTrue(torch.allclose(orig_output, new_output, atol=1e-6))

    def test_onnx_exportability(self) -> None:
        """Test that the model exports cleanly to ONNX opset 18 and verifies with ONNX and ONNX Runtime."""
        self.model.eval()
        dummy_input = torch.randn(1, self.config.seq_len, self.config.input_dim)

        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = os.path.join(tmpdir, "intrusion_model.onnx")

            # 1. Export to ONNX with opset 18
            torch.onnx.export(
                self.model,
                dummy_input,
                onnx_path,
                input_names=["input_flow"],
                output_names=["logits"],
                dynamic_axes={
                    "input_flow": {0: "batch_size"},
                    "logits": {0: "batch_size"},
                },
                opset_version=18,
            )

            # 2. Verify file exists and has content
            self.assertTrue(os.path.exists(onnx_path))
            self.assertGreater(os.path.getsize(onnx_path), 0)

            # 3. Load model with onnx and check model integrity
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)

            # 4. Compare PyTorch and ONNX Runtime outputs if onnxruntime is installed
            if HAS_ONNXRUNTIME:
                ort_session = ort.InferenceSession(
                    onnx_path, providers=["CPUExecutionProvider"]
                )
                input_name = ort_session.get_inputs()[0].name
                ort_inputs = {input_name: dummy_input.detach().cpu().numpy()}
                ort_outputs = ort_session.run(None, ort_inputs)

                with torch.no_grad():
                    torch_output = self.model(dummy_input).cpu().numpy()

                np.testing.assert_allclose(
                    torch_output, ort_outputs[0], rtol=1e-3, atol=1e-4
                )

    def test_invalid_input_exceptions(self) -> None:
        """Test ValueError is raised on invalid input rank or feature dimension."""
        # 2D input
        with self.assertRaises(ValueError):
            self.model(torch.randn(8, self.config.input_dim))

        # Wrong feature dimension
        with self.assertRaises(ValueError):
            self.model(torch.randn(8, self.config.seq_len, 99))


if __name__ == "__main__":
    unittest.main()
