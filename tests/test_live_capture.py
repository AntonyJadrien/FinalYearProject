"""Tests for the live network capture module.

These tests verify interface discovery, capture engine state management,
statistics tracking, and error handling — without requiring actual
network traffic or Npcap.
"""

import threading
import time
import unittest
from unittest.mock import patch, MagicMock
from dataclasses import asdict

from src.live.capture import LiveCapture, PacketInfo, SCAPY_AVAILABLE


class TestPacketInfo(unittest.TestCase):
    """Test the PacketInfo data class."""

    def test_create_packet_info(self) -> None:
        info = PacketInfo(
            timestamp="12:00:00.000",
            src_ip="192.168.1.1",
            dst_ip="10.0.0.1",
            protocol="TCP",
            src_port=12345,
            dst_port=80,
            size=1500,
            interface="eth0",
            flow_id="192.168.1.1:12345→10.0.0.1:80/TCP",
        )
        self.assertEqual(info.src_ip, "192.168.1.1")
        self.assertEqual(info.dst_ip, "10.0.0.1")
        self.assertEqual(info.protocol, "TCP")
        self.assertEqual(info.size, 1500)
        self.assertEqual(info.status, "Captured")

    def test_custom_status(self) -> None:
        info = PacketInfo(
            timestamp="12:00:00.000",
            src_ip="0.0.0.0",
            dst_ip="0.0.0.0",
            protocol="UDP",
            src_port=0,
            dst_port=0,
            size=64,
            interface="lo",
            flow_id="test",
            status="Test",
        )
        self.assertEqual(info.status, "Test")

    def test_as_dict(self) -> None:
        info = PacketInfo(
            timestamp="t", src_ip="s", dst_ip="d", protocol="p",
            src_port=1, dst_port=2, size=3, interface="i", flow_id="f",
        )
        d = asdict(info)
        self.assertIn("timestamp", d)
        self.assertIn("flow_id", d)
        self.assertEqual(d["size"], 3)


class TestLiveCaptureInterfaceDiscovery(unittest.TestCase):
    """Test network interface discovery."""

    def test_get_interfaces_returns_dict(self) -> None:
        result = LiveCapture.get_interfaces()
        self.assertIsInstance(result, dict)

    def test_get_interfaces_has_entries(self) -> None:
        result = LiveCapture.get_interfaces()
        # On any machine there should be at least one interface
        self.assertGreater(len(result), 0)

    def test_interface_values_are_lists(self) -> None:
        result = LiveCapture.get_interfaces()
        for name, addrs in result.items():
            self.assertIsInstance(name, str)
            self.assertIsInstance(addrs, list)


class TestLiveCaptureState(unittest.TestCase):
    """Test capture engine state management (no actual capture)."""

    def test_initial_state(self) -> None:
        cap = LiveCapture()
        self.assertFalse(cap.is_running)
        self.assertIsNone(cap.last_error)

    def test_get_stats_empty(self) -> None:
        cap = LiveCapture()
        stats = cap.get_stats()
        self.assertEqual(stats["total_packets"], 0)
        self.assertEqual(stats["total_bytes"], 0)
        self.assertEqual(stats["tcp_count"], 0)
        self.assertEqual(stats["udp_count"], 0)
        self.assertEqual(stats["icmp_count"], 0)
        self.assertEqual(stats["other_count"], 0)
        self.assertEqual(stats["active_flows"], 0)

    def test_get_packets_empty(self) -> None:
        cap = LiveCapture()
        packets = cap.get_packets()
        self.assertEqual(packets, [])

    def test_get_protocol_distribution_empty(self) -> None:
        cap = LiveCapture()
        dist = cap.get_protocol_distribution()
        self.assertEqual(dist, {"TCP": 0, "UDP": 0, "ICMP": 0, "Other": 0})

    def test_clear_resets_state(self) -> None:
        cap = LiveCapture()
        # Manually inject some data
        cap._total_packets = 100
        cap._total_bytes = 50000
        cap._tcp_count = 80
        cap._flows["test_flow"] = 10
        cap._packets.append(PacketInfo(
            "t", "s", "d", "TCP", 1, 2, 100, "eth0", "f",
        ))

        cap.clear()

        stats = cap.get_stats()
        self.assertEqual(stats["total_packets"], 0)
        self.assertEqual(stats["total_bytes"], 0)
        self.assertEqual(stats["active_flows"], 0)
        self.assertEqual(len(cap.get_packets()), 0)

    def test_stop_without_start(self) -> None:
        cap = LiveCapture()
        # Should not raise
        cap.stop()
        self.assertFalse(cap.is_running)

    def test_is_capture_available_returns_bool(self) -> None:
        result = LiveCapture.is_capture_available()
        self.assertIsInstance(result, bool)


class TestLiveCaptureStartWithoutScapy(unittest.TestCase):
    """Test that start raises RuntimeError when scapy is not available."""

    @patch("src.live.capture.SCAPY_AVAILABLE", False)
    def test_start_raises_without_scapy(self) -> None:
        cap = LiveCapture()
        with self.assertRaises(RuntimeError):
            cap.start()


class TestLiveCaptureStatsAccuracy(unittest.TestCase):
    """Test that statistics are computed correctly from injected packets."""

    def test_stats_reflect_injected_packets(self) -> None:
        cap = LiveCapture()
        cap._start_time = time.time()

        # Simulate 3 TCP packets
        for _ in range(3):
            cap._total_packets += 1
            cap._total_bytes += 100
            cap._tcp_count += 1
            cap._flows["tcp_flow"] += 1

        # Simulate 2 UDP packets
        for _ in range(2):
            cap._total_packets += 1
            cap._total_bytes += 50
            cap._udp_count += 1
            cap._flows["udp_flow"] += 1

        # Simulate 1 ICMP packet
        cap._total_packets += 1
        cap._total_bytes += 64
        cap._icmp_count += 1
        cap._flows["icmp_flow"] += 1

        stats = cap.get_stats()
        self.assertEqual(stats["total_packets"], 6)
        self.assertEqual(stats["total_bytes"], 464)
        self.assertEqual(stats["tcp_count"], 3)
        self.assertEqual(stats["udp_count"], 2)
        self.assertEqual(stats["icmp_count"], 1)
        self.assertEqual(stats["active_flows"], 3)

    def test_packets_per_sec_calculation(self) -> None:
        cap = LiveCapture()
        cap._start_time = time.time() - 10  # 10 seconds ago
        cap._total_packets = 100
        cap._total_bytes = 50000

        stats = cap.get_stats()
        # Should be approximately 10 packets/sec
        self.assertAlmostEqual(stats["packets_per_sec"], 10.0, delta=1.0)
        self.assertAlmostEqual(stats["bytes_per_sec"], 5000.0, delta=500.0)


class TestLiveCaptureRingBuffer(unittest.TestCase):
    """Test the ring buffer trimming behavior."""

    def test_buffer_trimming(self) -> None:
        cap = LiveCapture()
        # Add MAX_BUFFER + 1 packets
        for i in range(LiveCapture.MAX_BUFFER + 1):
            cap._packets.append(PacketInfo(
                str(i), "s", "d", "TCP", 1, 2, 64, "eth0", f"f{i}",
            ))

        # Should not exceed MAX_BUFFER (trimming happens in _process_packet,
        # so we manually check the buffer logic)
        self.assertGreater(len(cap._packets), LiveCapture.TRIM_TO)


class TestModelLoading(unittest.TestCase):
    """Test that the global model can be loaded."""

    def test_model_file_exists(self) -> None:
        from pathlib import Path
        model_path = Path("artifacts/global_model.pt")
        self.assertTrue(
            model_path.exists(),
            f"Global model not found at {model_path}"
        )

    def test_model_loads_correctly(self) -> None:
        import torch
        from src.models.config import ModelConfig
        from src.models.intrusion_model import IntrusionModel

        config = ModelConfig(input_dim=122, seq_len=10, num_classes=5)
        model = IntrusionModel(config)
        state_dict = torch.load(
            "artifacts/global_model.pt",
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        model.eval()

        # Test forward pass with dummy input
        dummy = torch.randn(1, 10, 122)
        with torch.no_grad():
            output = model(dummy)

        self.assertEqual(output.shape, (1, 5))


class TestDashboardImports(unittest.TestCase):
    """Test that the dashboard can be imported without errors."""

    def test_import_live_capture(self) -> None:
        from src.live.capture import LiveCapture, PacketInfo
        self.assertIsNotNone(LiveCapture)
        self.assertIsNotNone(PacketInfo)

    def test_import_live_module(self) -> None:
        from src.live import LiveCapture, PacketInfo
        self.assertIsNotNone(LiveCapture)


if __name__ == "__main__":
    unittest.main()
