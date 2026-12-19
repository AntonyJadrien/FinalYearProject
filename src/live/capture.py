"""Live network packet capture engine.

Captures real traffic from the local machine using scapy (if available)
and tracks per-packet metadata, flow state, and protocol statistics.

All statistics are derived from actual captured packets — no values
are fabricated or randomly generated.

Requirements:
    - scapy (Python package)
    - Npcap (Windows driver from https://npcap.com)

If scapy or Npcap is not available, the module reports the limitation
clearly rather than producing fake data.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict
from typing import Optional, Dict, List

import logging
import sys

# Suppress scapy's noisy startup warning about missing libpcap on Windows
logging.getLogger("scapy.loading").setLevel(logging.ERROR)

import psutil

# ---------------------------------------------------------------------------
# Scapy availability check
# ---------------------------------------------------------------------------
SCAPY_AVAILABLE = False
HAS_PCAP = False
_scapy_import_error: Optional[str] = None

try:
    from scapy.all import sniff, IP, TCP, UDP, ICMP, get_if_list, conf  # type: ignore
    SCAPY_AVAILABLE = True
    HAS_PCAP = bool(getattr(conf, "use_pcap", False))
except ImportError as exc:
    _scapy_import_error = (
        f"scapy is not installed: {exc}. "
        "Install with: pip install scapy"
    )
except Exception as exc:
    _scapy_import_error = (
        f"scapy import failed: {exc}. "
        "Ensure Npcap is installed (https://npcap.com)."
    )


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class PacketInfo:
    """Metadata extracted from a single captured packet."""

    timestamp: str
    src_ip: str
    dst_ip: str
    protocol: str
    src_port: int
    dst_port: int
    size: int
    interface: str
    flow_id: str
    status: str = "Captured"


# ---------------------------------------------------------------------------
# Capture engine
# ---------------------------------------------------------------------------

class LiveCapture:
    """Real-time network packet capture engine.

    Uses scapy for actual packet capture on the selected network interface.
    All statistics are computed from genuinely captured traffic.
    """

    # Maximum packets kept in the in-memory ring buffer
    MAX_BUFFER = 10_000
    TRIM_TO = 5_000

    def __init__(self) -> None:
        self._packets: List[PacketInfo] = []
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._interface: Optional[str] = None
        self._error: Optional[str] = None

        # Counters — derived exclusively from captured packets
        self._total_packets = 0
        self._total_bytes = 0
        self._tcp_count = 0
        self._udp_count = 0
        self._icmp_count = 0
        self._other_count = 0
        self._flows: Dict[str, int] = defaultdict(int)
        self._start_time: Optional[float] = None

    # ------------------------------------------------------------------
    # Interface discovery
    # ------------------------------------------------------------------

    @staticmethod
    def get_interfaces() -> Dict[str, List[str]]:
        """Discover available network interfaces with their IP addresses.

        Uses psutil which is always available on Windows.

        Returns:
            Dictionary mapping interface name to list of IP addresses.
        """
        result: Dict[str, List[str]] = {}
        for name, addrs in psutil.net_if_addrs().items():
            ips = [a.address for a in addrs if a.family.name in ("AF_INET", "AF_INET6")]
            if ips:
                result[name] = ips
        return result

    @staticmethod
    def get_scapy_interfaces() -> List[str]:
        """Get interface names as known to scapy.

        Returns an empty list if scapy is not available.
        """
        if not SCAPY_AVAILABLE:
            return []
        try:
            return get_if_list()
        except Exception:
            return []

    @staticmethod
    def is_capture_available() -> bool:
        """Return True if packet capture dependencies are available."""
        return SCAPY_AVAILABLE

    @staticmethod
    def has_pcap_driver() -> bool:
        """Return True if libpcap / Npcap provider is installed and ready."""
        return SCAPY_AVAILABLE and HAS_PCAP

    @staticmethod
    def get_capture_error() -> Optional[str]:
        """Return the reason capture is unavailable, or None."""
        if not SCAPY_AVAILABLE:
            return _scapy_import_error
        if sys.platform == "win32" and not HAS_PCAP:
            return (
                "Npcap driver not detected on Windows. "
                "Download and install Npcap from https://npcap.com "
                "with 'Install Npcap in WinPcap API-compatible Mode' enabled."
            )
        return None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_error(self) -> Optional[str]:
        return self._error

    def start(self, interface: Optional[str] = None) -> None:
        """Begin capturing packets on the specified interface.

        Args:
            interface: Network interface name. None uses the default.

        Raises:
            RuntimeError: If scapy / Npcap is not available.
        """
        if not SCAPY_AVAILABLE:
            raise RuntimeError(
                "Live capture unavailable: scapy is not installed. "
                f"Detail: {_scapy_import_error}"
            )
        if sys.platform == "win32" and not HAS_PCAP:
            raise RuntimeError(
                "Live packet capture requires the Npcap driver on Windows. "
                "Please download and install Npcap from https://npcap.com "
                "(with 'WinPcap API-compatible Mode' checked). "
                "All other tabs (FL, ZKP, and Model Demo) continue working independently."
            )
        if self._running:
            return

        self._running = True
        self._error = None
        self._interface = interface
        if self._start_time is None:
            self._start_time = time.time()

        self._thread = threading.Thread(
            target=self._capture_loop,
            daemon=True,
            name="LiveCapture",
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the capture loop."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def clear(self) -> None:
        """Reset all captured data and counters."""
        with self._lock:
            self._packets.clear()
            self._total_packets = 0
            self._total_bytes = 0
            self._tcp_count = 0
            self._udp_count = 0
            self._icmp_count = 0
            self._other_count = 0
            self._flows.clear()
            self._start_time = time.time() if self._running else None

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict:
        """Return current traffic statistics.

        All values are derived from actual captured packets.
        """
        with self._lock:
            elapsed = (
                max(time.time() - self._start_time, 0.1)
                if self._start_time
                else 1.0
            )
            return {
                "total_packets": self._total_packets,
                "total_bytes": self._total_bytes,
                "tcp_count": self._tcp_count,
                "udp_count": self._udp_count,
                "icmp_count": self._icmp_count,
                "other_count": self._other_count,
                "active_flows": len(self._flows),
                "packets_per_sec": round(self._total_packets / elapsed, 2),
                "bytes_per_sec": round(self._total_bytes / elapsed, 2),
                "elapsed_seconds": round(elapsed, 1),
            }

    def get_packets(self, limit: int = 100) -> List[PacketInfo]:
        """Return the most recent captured packets (newest last).

        Args:
            limit: Maximum number of packets to return.
        """
        with self._lock:
            return list(self._packets[-limit:])

    def get_protocol_distribution(self) -> Dict[str, int]:
        """Return protocol counts from actual captured traffic."""
        with self._lock:
            return {
                "TCP": self._tcp_count,
                "UDP": self._udp_count,
                "ICMP": self._icmp_count,
                "Other": self._other_count,
            }

    # ------------------------------------------------------------------
    # Internal capture loop
    # ------------------------------------------------------------------

    def _capture_loop(self) -> None:
        """Background thread: repeatedly sniff small batches of packets."""
        while self._running:
            try:
                sniff(
                    iface=self._interface,
                    prn=self._process_packet,
                    store=False,
                    count=20,
                    timeout=2,
                )
            except PermissionError:
                self._error = (
                    "Permission denied. Run as Administrator or "
                    "ensure Npcap is installed with WinPcap compatibility."
                )
                self._running = False
                break
            except OSError as exc:
                self._error = (
                    f"Capture error on interface '{self._interface}': {exc}. "
                    "Try selecting a different interface."
                )
                self._running = False
                break
            except Exception as exc:
                self._error = f"Unexpected capture error: {exc}"
                self._running = False
                break

    def _process_packet(self, pkt) -> None:  # type: ignore[override]
        """Extract metadata from a single captured packet."""
        if not self._running:
            return

        try:
            src_ip = dst_ip = "N/A"
            src_port = dst_port = 0
            protocol = "Other"
            size = len(bytes(pkt))

            if IP in pkt:
                src_ip = pkt[IP].src
                dst_ip = pkt[IP].dst

            if TCP in pkt:
                protocol = "TCP"
                src_port = pkt[TCP].sport
                dst_port = pkt[TCP].dport
            elif UDP in pkt:
                protocol = "UDP"
                src_port = pkt[UDP].sport
                dst_port = pkt[UDP].dport
            elif ICMP in pkt:
                protocol = "ICMP"

            flow_id = f"{src_ip}:{src_port}→{dst_ip}:{dst_port}/{protocol}"

            info = PacketInfo(
                timestamp=datetime.now().strftime("%H:%M:%S.%f")[:-3],
                src_ip=src_ip,
                dst_ip=dst_ip,
                protocol=protocol,
                src_port=src_port,
                dst_port=dst_port,
                size=size,
                interface=self._interface or "default",
                flow_id=flow_id,
                status="Captured",
            )

            with self._lock:
                self._packets.append(info)
                self._total_packets += 1
                self._total_bytes += size

                if protocol == "TCP":
                    self._tcp_count += 1
                elif protocol == "UDP":
                    self._udp_count += 1
                elif protocol == "ICMP":
                    self._icmp_count += 1
                else:
                    self._other_count += 1

                self._flows[flow_id] += 1

                # Trim ring buffer
                if len(self._packets) > self.MAX_BUFFER:
                    self._packets = self._packets[-self.TRIM_TO :]

        except Exception:
            pass  # Skip malformed packets silently
