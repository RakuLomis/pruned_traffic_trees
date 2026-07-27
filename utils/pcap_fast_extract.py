from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple
import os

import yaml
from tqdm import tqdm
import pandas as pd

try:
    from scapy.all import PcapReader, Ether, IP, TCP, UDP  # type: ignore
except Exception:  # pragma: no cover
    PcapReader = None
    Ether = IP = TCP = UDP = None


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except Exception:
        return default


def _safe_hex_byte_to_int(v: str, default: int = 0) -> int:
    try:
        return int(str(v), 16)
    except Exception:
        return default


def _to_raw_hex_int(v: Any, width: Optional[int] = None) -> str:
    try:
        iv = int(v)
    except Exception:
        iv = 0
    if iv < 0:
        iv = 0
    if width is None:
        return format(iv, "x")
    return format(iv, f"0{int(width)}x")


@dataclass
class FastExtractConfig:
    packet_limit_per_pcap: Optional[int]
    value_format: str
    include_payload_stats: bool
    quic_ports: Tuple[int, ...]
    vmess_tcp_ports: Tuple[int, ...]
    vmess_udp_ports: Tuple[int, ...]


def load_fast_extract_config(path: str) -> FastExtractConfig:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ext = cfg.get("extractor", {})
    custom = ext.get("custom_protocols", {})
    quic = custom.get("quic", {})
    vmess = custom.get("vmess", {})
    return FastExtractConfig(
        packet_limit_per_pcap=ext.get("packet_limit_per_pcap", None),
        value_format=str(ext.get("value_format", "raw_hex")),
        include_payload_stats=bool(ext.get("include_payload_stats", True)),
        quic_ports=tuple(int(x) for x in quic.get("udp_port_hints", [443, 4433, 8443])),
        vmess_tcp_ports=tuple(int(x) for x in vmess.get("tcp_port_hints", [])),
        vmess_udp_ports=tuple(int(x) for x in vmess.get("udp_port_hints", [])),
    )


def _mac_to_raw_hex(mac: str) -> str:
    m = str(mac).strip().lower().replace(":", "").replace("-", "")
    return m if m else "000000000000"


def _ip_to_raw_hex(ip: str) -> str:
    parts = str(ip).strip().split(".")
    if len(parts) != 4:
        return "00000000"
    try:
        return "".join(f"{max(0, min(255, int(p))):02x}" for p in parts)
    except Exception:
        return "00000000"


def load_expected_columns(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    fields = cfg.get("fields", {})
    ordered_groups = ["core", "ethernet", "ip", "tcp", "udp", "tls_basic", "flow_stats", "custom"]
    cols: List[str] = []
    for g in ordered_groups:
        for c in fields.get(g, []):
            if c not in cols:
                cols.append(str(c))
    return cols


def _decode_tls_basic(l4_payload: bytes) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not l4_payload or len(l4_payload) < 5:
        return out
    ct = l4_payload[0]
    ver = (l4_payload[1] << 8) | l4_payload[2]
    rec_len = (l4_payload[3] << 8) | l4_payload[4]
    out["tls.record.content_type"] = _to_raw_hex_int(ct)
    out["tls.record.version"] = _to_raw_hex_int(ver)
    out["tls.record.length"] = _to_raw_hex_int(rec_len)
    if ct == 22 and len(l4_payload) >= 9:
        hs_type = l4_payload[5]
        hs_len = (l4_payload[6] << 16) | (l4_payload[7] << 8) | l4_payload[8]
        out["tls.handshake.type"] = _to_raw_hex_int(hs_type)
        out["tls.handshake.length"] = _to_raw_hex_int(hs_len)
    return out


def _decode_quic_basic(udp_payload: bytes) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not udp_payload:
        return out
    first = udp_payload[0]
    is_long = 1 if (first & 0x80) else 0
    out["quic.is_long_header"] = _to_raw_hex_int(is_long)
    if is_long and len(udp_payload) >= 5:
        out["quic.version"] = _to_raw_hex_int(int.from_bytes(udp_payload[1:5], byteorder="big", signed=False))
        out["quic.packet_type"] = _to_raw_hex_int((first >> 4) & 0x03)
    return out


def _decode_vmess_marker(payload: bytes) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not payload:
        return out
    # Lightweight placeholder marker for custom-protocol experiments.
    out["vmess.marker"] = _to_raw_hex_int(payload[0])
    return out


def iter_packet_rows_from_pcap(
    pcap_path: str,
    label: str,
    cfg: FastExtractConfig,
) -> Iterable[Dict[str, Any]]:
    if PcapReader is None:
        raise RuntimeError("scapy is not available. Please install scapy in your env.")

    with PcapReader(pcap_path) as reader:
        for i, pkt in enumerate(reader, start=1):
            if cfg.packet_limit_per_pcap is not None and i > int(cfg.packet_limit_per_pcap):
                break

            row: Dict[str, Any] = {
                "frame.number": _to_raw_hex_int(i),
                "frame.time_epoch": _to_raw_hex_int(int(float(getattr(pkt, "time", 0.0) or 0.0))),
                "frame.len": _to_raw_hex_int(len(pkt)),
                "label": label,
            }

            if Ether is not None and pkt.haslayer(Ether):
                eth = pkt[Ether]
                row["eth.type"] = _to_raw_hex_int(_safe_int(getattr(eth, "type", 0)))
                eth_src_raw = _mac_to_raw_hex(str(getattr(eth, "src", "00:00:00:00:00:00")))
                eth_dst_raw = _mac_to_raw_hex(str(getattr(eth, "dst", "00:00:00:00:00:00")))
                if cfg.value_format == "raw_hex":
                    row["eth.src"] = eth_src_raw
                    row["eth.dst"] = eth_dst_raw
                else:
                    row["eth.src"] = str(getattr(eth, "src", "00:00:00:00:00:00"))
                    row["eth.dst"] = str(getattr(eth, "dst", "00:00:00:00:00:00"))
                src_first = _safe_int(str(row["eth.src"]).split(":")[0], 0)
                dst_first = _safe_int(str(row["eth.dst"]).split(":")[0], 0)
                if cfg.value_format == "raw_hex":
                    src_first = _safe_hex_byte_to_int(eth_src_raw[0:2], 0)
                    dst_first = _safe_hex_byte_to_int(eth_dst_raw[0:2], 0)
                row["eth.src.ig"] = src_first & 0x01
                row["eth.src.lg"] = (src_first >> 1) & 0x01
                row["eth.dst.ig"] = dst_first & 0x01
                row["eth.dst.lg"] = (dst_first >> 1) & 0x01
                row["eth.src.ig"] = _to_raw_hex_int(row["eth.src.ig"])
                row["eth.src.lg"] = _to_raw_hex_int(row["eth.src.lg"])
                row["eth.dst.ig"] = _to_raw_hex_int(row["eth.dst.ig"])
                row["eth.dst.lg"] = _to_raw_hex_int(row["eth.dst.lg"])

            l4_payload = b""
            tcp_sport = tcp_dport = udp_sport = udp_dport = None

            if IP is not None and pkt.haslayer(IP):
                ip = pkt[IP]
                row["ip.version"] = _to_raw_hex_int(_safe_int(getattr(ip, "version", 0)))
                row["ip.hdr_len"] = _to_raw_hex_int(_safe_int(getattr(ip, "ihl", 0)) * 4)
                row["ip.len"] = _to_raw_hex_int(_safe_int(getattr(ip, "len", 0)))
                row["ip.id"] = _to_raw_hex_int(_safe_int(getattr(ip, "id", 0)))
                row["ip.ttl"] = _to_raw_hex_int(_safe_int(getattr(ip, "ttl", 0)))
                row["ip.proto"] = _to_raw_hex_int(_safe_int(getattr(ip, "proto", 0)))
                row["ip.checksum"] = _to_raw_hex_int(_safe_int(getattr(ip, "chksum", 0)))
                ip_src = str(getattr(ip, "src", "0.0.0.0"))
                ip_dst = str(getattr(ip, "dst", "0.0.0.0"))
                if cfg.value_format == "raw_hex":
                    row["ip.src"] = _ip_to_raw_hex(ip_src)
                    row["ip.dst"] = _ip_to_raw_hex(ip_dst)
                else:
                    row["ip.src"] = ip_src
                    row["ip.dst"] = ip_dst
                tos = _safe_int(getattr(ip, "tos", 0))
                row["ip.dsfield"] = _to_raw_hex_int(tos)
                row["ip.dsfield.dscp"] = _to_raw_hex_int((tos >> 2) & 0x3F)
                row["ip.dsfield.ecn"] = _to_raw_hex_int(tos & 0x03)
                flags = _safe_int(getattr(ip, "flags", 0))
                row["ip.flags"] = _to_raw_hex_int(flags)
                row["ip.flags.rb"] = _to_raw_hex_int(1 if (flags & 0x04) else 0)
                row["ip.flags.df"] = _to_raw_hex_int(1 if (flags & 0x02) else 0)
                row["ip.flags.mf"] = _to_raw_hex_int(1 if (flags & 0x01) else 0)
                row["ip.frag_offset"] = _to_raw_hex_int(_safe_int(getattr(ip, "frag", 0)))

            if TCP is not None and pkt.haslayer(TCP):
                tcp = pkt[TCP]
                tcp_sport = _safe_int(getattr(tcp, "sport", 0))
                tcp_dport = _safe_int(getattr(tcp, "dport", 0))
                row["tcp.srcport"] = _to_raw_hex_int(tcp_sport)
                row["tcp.dstport"] = _to_raw_hex_int(tcp_dport)
                row["tcp.seq"] = _to_raw_hex_int(_safe_int(getattr(tcp, "seq", 0)))
                row["tcp.seq_raw"] = row["tcp.seq"]
                row["tcp.ack"] = _to_raw_hex_int(_safe_int(getattr(tcp, "ack", 0)))
                row["tcp.ack_raw"] = row["tcp.ack"]
                row["tcp.hdr_len"] = _to_raw_hex_int(_safe_int(getattr(tcp, "dataofs", 0)) * 4)
                row["tcp.window_size"] = _to_raw_hex_int(_safe_int(getattr(tcp, "window", 0)))
                row["tcp.window_size_value"] = row["tcp.window_size"]
                row["tcp.window_size_scalefactor"] = _to_raw_hex_int(0)
                row["tcp.checksum"] = _to_raw_hex_int(_safe_int(getattr(tcp, "chksum", 0)))
                row["tcp.urgent_pointer"] = _to_raw_hex_int(_safe_int(getattr(tcp, "urgptr", 0)))
                row["tcp.stream"] = _to_raw_hex_int(0)
                f = _safe_int(getattr(tcp, "flags", 0))
                row["tcp.flags"] = _to_raw_hex_int(f)
                row["tcp.flags.res"] = _to_raw_hex_int(0)
                row["tcp.flags.ae"] = _to_raw_hex_int(0)
                row["tcp.flags.cwr"] = _to_raw_hex_int(1 if (f & 0x80) else 0)
                row["tcp.flags.ece"] = _to_raw_hex_int(1 if (f & 0x40) else 0)
                row["tcp.flags.urg"] = _to_raw_hex_int(1 if (f & 0x20) else 0)
                row["tcp.flags.fin"] = _to_raw_hex_int(1 if (f & 0x01) else 0)
                row["tcp.flags.syn"] = _to_raw_hex_int(1 if (f & 0x02) else 0)
                row["tcp.flags.reset"] = _to_raw_hex_int(1 if (f & 0x04) else 0)
                row["tcp.flags.push"] = _to_raw_hex_int(1 if (f & 0x08) else 0)
                row["tcp.flags.ack"] = _to_raw_hex_int(1 if (f & 0x10) else 0)
                raw = bytes(tcp.payload) if getattr(tcp, "payload", None) else b""
                l4_payload = raw
                row["tcp.len"] = _to_raw_hex_int(len(raw))

            elif UDP is not None and pkt.haslayer(UDP):
                udp = pkt[UDP]
                udp_sport = _safe_int(getattr(udp, "sport", 0))
                udp_dport = _safe_int(getattr(udp, "dport", 0))
                row["udp.srcport"] = _to_raw_hex_int(udp_sport)
                row["udp.dstport"] = _to_raw_hex_int(udp_dport)
                row["udp.length"] = _to_raw_hex_int(_safe_int(getattr(udp, "len", 0)))
                raw = bytes(udp.payload) if getattr(udp, "payload", None) else b""
                l4_payload = raw

            if cfg.include_payload_stats:
                if "ip.len" in row:
                    row["flow.bytes_l3"] = row["ip.len"]
                row["flow.l4_payload_len"] = _to_raw_hex_int(len(l4_payload))

            row.update(_decode_tls_basic(l4_payload))

            if udp_sport in cfg.quic_ports or udp_dport in cfg.quic_ports:
                row.update(_decode_quic_basic(l4_payload))

            if tcp_sport in cfg.vmess_tcp_ports or tcp_dport in cfg.vmess_tcp_ports:
                row.update(_decode_vmess_marker(l4_payload))
            if udp_sport in cfg.vmess_udp_ports or udp_dport in cfg.vmess_udp_ports:
                row.update(_decode_vmess_marker(l4_payload))

            yield row


def collect_pcap_files_by_label(dataset_root: str) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = {}
    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(dataset_root)
    for label in sorted(os.listdir(dataset_root)):
        label_dir = os.path.join(dataset_root, label)
        if not os.path.isdir(label_dir):
            continue
        files = []
        for fn in os.listdir(label_dir):
            if fn.lower().endswith((".pcap", ".pcapng")):
                files.append(os.path.join(label_dir, fn))
        if files:
            groups[label] = sorted(files)
    return groups


def convert_dataset_pcaps_to_label_csvs(
    dataset_root: str,
    output_dir: str,
    config_path: str,
) -> Dict[str, Any]:
    import pandas as pd

    cfg = load_fast_extract_config(config_path)
    expected_cols = load_expected_columns(config_path)
    groups = collect_pcap_files_by_label(dataset_root)
    os.makedirs(output_dir, exist_ok=True)
    summary: Dict[str, Any] = {"labels": {}, "total_packets": 0}

    for label, pcap_files in tqdm(groups.items(), desc="[V2] Labels", leave=True):
        out_csv = os.path.join(output_dir, f"{label}.csv")
        header: Optional[List[str]] = None
        label_packets = 0
        first_write = True

        chunk_rows: List[Dict[str, Any]] = []
        chunk_size = 20000
        for pcap_path in tqdm(pcap_files, desc=f"[V2:{label}] pcaps", leave=False):
            for row in iter_packet_rows_from_pcap(pcap_path=pcap_path, label=label, cfg=cfg):
                chunk_rows.append(row)
                if len(chunk_rows) >= chunk_size:
                    df = pd.DataFrame(chunk_rows)
                    if header is None:
                        header = expected_cols if expected_cols else list(df.columns)
                    df = df.reindex(columns=header)
                    df.to_csv(out_csv, mode=("w" if first_write else "a"), header=first_write, index=False)
                    first_write = False
                    count = int(df.shape[0])
                    label_packets += count
                    summary["total_packets"] += count
                    chunk_rows.clear()

        if chunk_rows:
            df = pd.DataFrame(chunk_rows)
            if header is None:
                header = expected_cols if expected_cols else list(df.columns)
            df = df.reindex(columns=header)
            df.to_csv(out_csv, mode=("w" if first_write else "a"), header=first_write, index=False)
            first_write = False
            count = int(df.shape[0])
            label_packets += count
            summary["total_packets"] += count

        summary["labels"][label] = {
            "pcap_count": len(pcap_files),
            "packet_count": label_packets,
            "csv_path": out_csv,
        }

    return summary


def convert_single_pcap_to_csv(
    pcap_path: str,
    label: str,
    output_csv_path: str,
    config_path: str,
) -> Dict[str, Any]:
    import pandas as pd

    cfg = load_fast_extract_config(config_path)
    expected_cols = load_expected_columns(config_path)
    rows: List[Dict[str, Any]] = []
    for row in tqdm(iter_packet_rows_from_pcap(pcap_path=pcap_path, label=label, cfg=cfg), desc="[V2-single] packets", leave=True):
        rows.append(row)
    df = pd.DataFrame(rows)
    if expected_cols:
        df = df.reindex(columns=expected_cols)
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df.to_csv(output_csv_path, index=False)
    nonzero_cols = int((df != 0).any(axis=0).sum()) if not df.empty else 0
    return {
        "pcap_path": pcap_path,
        "output_csv_path": output_csv_path,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "nonzero_columns": nonzero_cols,
    }
