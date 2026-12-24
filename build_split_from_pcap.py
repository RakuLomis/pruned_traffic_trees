from __future__ import annotations

import csv
import json
import random
import sqlite3
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from utils.dataframe_tools import build_stream_id_from_five_tuple
from utils.pcap_tools_enhance import stream_pcap_to_csv_chunked
from utils.pcap_extract.flow_key import FlowKey

try:
    from scapy.all import IP, IPv6, PcapReader, TCP, UDP  # type: ignore
except Exception:  # pragma: no cover
    IP = IPv6 = PcapReader = TCP = UDP = None


@dataclass
class SplitFromPcapConfig:
    dataset_name: str = "cstnet_tls_1.3"
    raw_root: str = "./data/raw"
    output_root: str = "./data/processed_strict"

    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    seed: int = 42
    tshark_timeout_sec: int = 20

    # performance
    max_workers: int = 4
    db_batch_size: int = 1000
    incremental_cache: bool = True
    export_chunk_size: int = 50000

    # pipeline switches
    run_split_indexing: bool = True
    run_csv_export: bool = True

    # export options
    force_overwrite_csv: bool = False


USER_SETTINGS: Dict[str, Any] = {
    "dataset_name": "cstnet_tls_1.3",
    "raw_root": "./data/raw",
    "output_root": "./data/processed_strict",
    "train_ratio": 0.8,
    "val_ratio": 0.1,
    "test_ratio": 0.1,
    "seed": 42,
    "tshark_timeout_sec": 20,
    "max_workers": 4,
    "db_batch_size": 1000,
    "incremental_cache": True,
    "export_chunk_size": 50000,
    "run_split_indexing": True,
    "run_csv_export": True,
    "force_overwrite_csv": False,
}


def build_cfg(settings: Dict[str, Any]) -> SplitFromPcapConfig:
    cfg = SplitFromPcapConfig()
    for k, v in settings.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    s = float(cfg.train_ratio + cfg.val_ratio + cfg.test_ratio)
    if abs(s - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1.0, got {s}")
    return cfg


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def run_first_packet_flow_key(pcap_path: Path, timeout_sec: int = 20) -> str:
    if PcapReader is not None:
        try:
            with PcapReader(str(pcap_path)) as reader:
                for packet in reader:
                    if IP is not None and packet.haslayer(IP):
                        network = packet[IP]
                        version, protocol = 4, int(network.proto)
                    elif IPv6 is not None and packet.haslayer(IPv6):
                        network = packet[IPv6]
                        version, protocol = 6, int(network.nh)
                    else:
                        continue
                    if TCP is not None and packet.haslayer(TCP):
                        transport = packet[TCP]
                    elif UDP is not None and packet.haslayer(UDP):
                        transport = packet[UDP]
                    else:
                        transport = None
                    key = FlowKey.bidirectional(
                        ip_version=version,
                        protocol=protocol,
                        src_address=str(network.src),
                        dst_address=str(network.dst),
                        src_port=int(transport.sport) if transport is not None else 0,
                        dst_port=int(transport.dport) if transport is not None else 0,
                    )
                    return key.stable_string()
        except Exception:
            pass

    # Compatibility fallback when Scapy cannot read the capture/link type.
    cmd = [
        "tshark", "-r", str(pcap_path), "-c", "1", "-T", "fields",
        "-E", "separator=\t", "-E", "occurrence=f", "-E", "header=n",
        "-e", "ip.src", "-e", "ip.dst", "-e", "ip.proto",
        "-e", "tcp.srcport", "-e", "tcp.dstport",
        "-e", "udp.srcport", "-e", "udp.dstport",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
        if res.returncode != 0:
            return f"unknown::{pcap_path.name}"
        line = (res.stdout or "").strip()
        if not line:
            return f"unknown::{pcap_path.name}"
        parts = line.split("\t") + [""] * 7
        ip_src, ip_dst, ip_proto, tcp_sp, tcp_dp, udp_sp, udp_dp = parts[:7]
        sp = tcp_sp or udp_sp or "0"
        dp = tcp_dp or udp_dp or "0"
        proto = ip_proto or ("6" if tcp_sp or tcp_dp else ("17" if udp_sp or udp_dp else "0"))
        a = f"{ip_src}:{sp}"
        b = f"{ip_dst}:{dp}"
        if a <= b:
            return f"{ip_src}|{ip_dst}|{sp}|{dp}|{proto}"
        return f"{ip_dst}|{ip_src}|{dp}|{sp}|{proto}"
    except Exception:
        return f"unknown::{pcap_path.name}"


def _extract_flow_task(task: Tuple[str, str, int]) -> Tuple[str, str]:
    # task: (dataset_dir_str, rel_path, timeout_sec)
    dataset_dir_str, rel_path, timeout_sec = task
    fk = run_first_packet_flow_key(Path(dataset_dir_str) / rel_path, timeout_sec=timeout_sec)
    return rel_path, fk


def init_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA cache_size=-200000;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS samples (
            sample_id TEXT PRIMARY KEY,
            rel_path TEXT NOT NULL,
            label TEXT NOT NULL,
            flow_key TEXT NOT NULL,
            file_mtime REAL,
            file_size INTEGER,
            split TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_flow ON samples(flow_key)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_split ON samples(split)")
    conn.commit()
    return conn


def scan_and_index(cfg: SplitFromPcapConfig, dataset_dir: Path, conn: sqlite3.Connection) -> None:
    existing: Dict[str, Tuple[float, int]] = {}
    if cfg.incremental_cache:
        for sid, mt, sz in conn.execute("SELECT sample_id, file_mtime, file_size FROM samples"):
            if mt is not None and sz is not None:
                existing[str(sid)] = (float(mt), int(sz))

    tasks: List[Tuple[str, str, str, float, int]] = []
    for label_dir in sorted([p for p in dataset_dir.iterdir() if p.is_dir()]):
        label = label_dir.name
        for pcap in label_dir.rglob("*"):
            if not pcap.is_file() or pcap.suffix.lower() not in {".pcap", ".pcapng"}:
                continue
            rel = pcap.relative_to(dataset_dir).as_posix()
            st = pcap.stat()
            cur = (float(st.st_mtime), int(st.st_size))
            prev = existing.get(rel)
            if cfg.incremental_cache and prev is not None and abs(prev[0] - cur[0]) < 1e-6 and prev[1] == cur[1]:
                continue
            tasks.append((rel, rel, label, cur[0], cur[1]))

    if not tasks:
        print("[scan] no new/changed files")
        return

    meta_by_rel: Dict[str, Tuple[str, float, int]] = {}
    mp_tasks: List[Tuple[str, str, int]] = []
    for rel_path, sample_id, label, mt, sz in tasks:
        meta_by_rel[rel_path] = (label, mt, sz)
        mp_tasks.append((str(dataset_dir), rel_path, int(cfg.tshark_timeout_sec)))

    buf: List[Tuple[str, str, str, str, float, int]] = []
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.max_workers))) as ex:
        futs = [ex.submit(_extract_flow_task, t) for t in mp_tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="[scan] extract flow_key", leave=True):
            rel_path, flow_key = fut.result()
            label, mt, sz = meta_by_rel[rel_path]
            buf.append((rel_path, rel_path, label, flow_key, mt, sz))
            if len(buf) >= max(100, int(cfg.db_batch_size)):
                conn.executemany(
                    "INSERT OR REPLACE INTO samples(sample_id, rel_path, label, flow_key, file_mtime, file_size, split) VALUES (?, ?, ?, ?, ?, ?, NULL)",
                    buf,
                )
                conn.commit()
                buf.clear()
    if buf:
        conn.executemany(
            "INSERT OR REPLACE INTO samples(sample_id, rel_path, label, flow_key, file_mtime, file_size, split) VALUES (?, ?, ?, ?, ?, ?, NULL)",
            buf,
        )
        conn.commit()


def build_targets(conn: sqlite3.Connection, cfg: SplitFromPcapConfig) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for label, cnt in conn.execute("SELECT label, COUNT(*) FROM samples GROUP BY label"):
        cnt = int(cnt)
        tr = int(round(cnt * cfg.train_ratio))
        va = int(round(cnt * cfg.val_ratio))
        te = cnt - tr - va
        out[str(label)] = {"train": tr, "val": va, "test": te}
    return out


def assign_groups(conn: sqlite3.Connection, cfg: SplitFromPcapConfig, targets: Dict[str, Dict[str, int]]) -> None:
    rng = random.Random(cfg.seed)
    cur = {lab: {"train": 0, "val": 0, "test": 0} for lab in targets.keys()}
    flow_keys = [r[0] for r in conn.execute("SELECT DISTINCT flow_key FROM samples")]
    rng.shuffle(flow_keys)

    for fk in tqdm(flow_keys, desc="[split] assign groups", leave=True):
        group_counts: Dict[str, int] = {}
        for lab, cnt in conn.execute("SELECT label, COUNT(*) FROM samples WHERE flow_key=? GROUP BY label", (fk,)):
            group_counts[str(lab)] = int(cnt)

        best_split = None
        best_cost = None
        for split in ("train", "val", "test"):
            cost = 0.0
            for lab, gcnt in group_counts.items():
                tgt = targets[lab][split]
                after = cur[lab][split] + gcnt
                overflow = max(0, after - tgt)
                cost += overflow * 10.0
                if tgt > 0:
                    cost += abs(after - tgt) / float(tgt)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_split = split

        assert best_split is not None
        conn.execute("UPDATE samples SET split=? WHERE flow_key=?", (best_split, fk))
        for lab, gcnt in group_counts.items():
            cur[lab][best_split] += gcnt
    conn.commit()


def export_split_artifacts(conn: sqlite3.Connection, meta_dir: Path) -> None:
    ensure_dir(meta_dir)
    total = int(conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0])

    manifest = meta_dir / "split_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "rel_path", "label", "flow_key", "split"])
        rows = conn.execute("SELECT sample_id, rel_path, label, flow_key, split FROM samples ORDER BY sample_id")
        for row in tqdm(rows, total=total, desc="[export] manifest", leave=True):
            w.writerow(row)

    split_indices = {"train": [], "val": [], "test": []}
    for split in split_indices.keys():
        for (sid,) in conn.execute("SELECT sample_id FROM samples WHERE split=? ORDER BY sample_id", (split,)):
            split_indices[split].append(sid)
    with (meta_dir / "split_indices.json").open("w", encoding="utf-8") as f:
        json.dump(split_indices, f, indent=2, ensure_ascii=False)

    stats = {
        "samples": {s: int(c) for s, c in conn.execute("SELECT split, COUNT(*) FROM samples GROUP BY split")},
        "labels": {},
    }
    labels = {}
    for split, label, cnt in conn.execute("SELECT split, label, COUNT(*) FROM samples GROUP BY split, label"):
        labels.setdefault(str(label), {})[str(split)] = int(cnt)
    stats["labels"] = labels
    with (meta_dir / "split_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)


def verify_no_flow_leakage(conn: sqlite3.Connection, meta_dir: Path) -> None:
    leakage = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        q = """
        SELECT COUNT(*) FROM (
            SELECT DISTINCT flow_key FROM samples WHERE split=?
            INTERSECT
            SELECT DISTINCT flow_key FROM samples WHERE split=?
        ) x
        """
        leakage[f"{a}_{b}_overlap"] = int(conn.execute(q, (a, b)).fetchone()[0])
    with (meta_dir / "leakage_report.json").open("w", encoding="utf-8") as f:
        json.dump(leakage, f, indent=2, ensure_ascii=False)


def export_split_csv_direct(cfg: SplitFromPcapConfig, conn: sqlite3.Connection, dataset_dir: Path, split_dir: Path) -> None:
    ensure_dir(split_dir)
    mapping = {
        "train": split_dir / "train_set.csv",
        "val": split_dir / "validation_set.csv",
        "test": split_dir / "test_set.csv",
    }

    for split, out_csv in tqdm(list(mapping.items()), desc="[csv] direct export", leave=True):
        if out_csv.exists() and not cfg.force_overwrite_csv:
            print(f"[csv] skip existing: {out_csv}")
            continue
        if out_csv.exists() and cfg.force_overwrite_csv:
            out_csv.unlink()

        total = int(conn.execute("SELECT COUNT(*) FROM samples WHERE split=?", (split,)).fetchone()[0])
        if total <= 0:
            continue

        header_list = None
        with out_csv.open("w", encoding="utf-8", newline="") as fout:
            rows = conn.execute("SELECT rel_path, label FROM samples WHERE split=? ORDER BY sample_id", (split,))
            for rel_path, label in tqdm(rows, total=total, desc=f"[csv:{split}] pcap->csv", leave=True):
                pcap_path = dataset_dir / str(rel_path)
                ok, header_list = stream_pcap_to_csv_chunked(
                    pcap_path=str(pcap_path),
                    output_csv_file=fout,
                    label=str(label),
                    header_list=header_list,
                    chunk_size=int(max(1000, cfg.export_chunk_size)),
                    debug=False,
                )
                if not ok:
                    continue

        tmp_stream = Path(str(out_csv) + ".tmp_stream_id.csv")
        build_stream_id_from_five_tuple(
            input_csv_path=str(out_csv),
            output_csv_path=str(tmp_stream),
            chunksize=200000,
            drop_tcp_stream=True,
        )
        tmp_stream.replace(out_csv)


def main() -> None:
    cfg = build_cfg(USER_SETTINGS)
    dataset_dir = Path(cfg.raw_root) / cfg.dataset_name
    if not dataset_dir.exists():
        raise FileNotFoundError(dataset_dir)

    out_root = Path(cfg.output_root)
    split_dir = out_root / "datasets_split" / cfg.dataset_name
    meta_dir = out_root / "split_indices" / cfg.dataset_name
    db_path = meta_dir / "split_work.db"

    ensure_dir(meta_dir)
    conn = init_db(db_path)

    if cfg.run_split_indexing:
        print("[1/3] scan & index")
        scan_and_index(cfg, dataset_dir, conn)
        print("[2/3] assign split groups")
        targets = build_targets(conn, cfg)
        assign_groups(conn, cfg, targets)
        print("[3/3] export split artifacts")
        export_split_artifacts(conn, meta_dir)
        verify_no_flow_leakage(conn, meta_dir)
    else:
        print("[skip] run_split_indexing=False")

    if cfg.run_csv_export:
        print("[csv] exporting train/val/test directly from indices")
        export_split_csv_direct(cfg, conn, dataset_dir, split_dir)
    else:
        print("[skip] run_csv_export=False")

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "dataset_dir": str(dataset_dir),
        "split_dir": str(split_dir),
        "meta_dir": str(meta_dir),
        "artifacts": {
            "split_manifest": str(meta_dir / "split_manifest.csv"),
            "split_indices": str(meta_dir / "split_indices.json"),
            "split_stats": str(meta_dir / "split_stats.json"),
            "leakage_report": str(meta_dir / "leakage_report.json"),
            "train_csv": str(split_dir / "train_set.csv"),
            "val_csv": str(split_dir / "validation_set.csv"),
            "test_csv": str(split_dir / "test_set.csv"),
        },
    }
    with (meta_dir / "split_pipeline_report.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    conn.close()
    print(f"[Done] report: {meta_dir / 'split_pipeline_report.json'}")


if __name__ == "__main__":
    main()
