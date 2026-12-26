"""SII-free causal flow direction, modular counter offsets, and observed-only numerical normalization."""
from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np
import pandas as pd


VALID_COUNTER_MODES = ("legacy_raw", "flow_relative_v2")
VALID_NUMERICAL_MODES = ("legacy_bn", "presence_norm_v2")
MISSING_STRINGS = {"", "nan", "none", "null", "__oov__", "<nan>"}

MOD32 = 1 << 32
MOD31 = 1 << 31
MOD16 = 1 << 16

TLS_VISIBLE_CANDIDATES = (
    "tls.record.content_type",
    "tls.record.version",
    "tls.record.length",
    "tls.handshake.type",
    "tls.handshake.length",
    "tls.handshake.version",
    "tls.handshake.ciphersuite",
    "tls.handshake.comp_method",
    "tls.handshake.extensions_length",
    "tls.handshake.extension.type",
    "tls.handshake.extension.len",
    "tls.handshake.cipher_suites_length",
    "tls.handshake.comp_methods_length",
    "tls.handshake.extensions_alpn_str",
    "tls.handshake.sig_hash_alg_len",
    "tls.handshake.sig_hash_alg",
)

RELATIVE_COUNTER_FIELDS = frozenset(
    {
        "tcp.seq",
        "tcp.seq_raw",
        "tcp.ack",
        "tcp.ack_raw",
        "ip.id",
        "tcp.options.timestamp",
        "tcp.options.timestamp.tsval",
        "tcp.options.timestamp.tsecr",
        "tcp.options.sack_le",
        "tcp.options.sack_re",
    }
)


def is_present_series(series: pd.Series) -> np.ndarray:
    """Return boolean presence mask matching PTT canonical CSV tokens."""
    present = series.notna()
    text = series.astype(str).str.strip().str.lower()
    present = present & ~text.isin(MISSING_STRINGS)
    return present.fillna(False).to_numpy(dtype=bool)


def hex_col_to_int64(series: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Decode canonical hexadecimal CSV column into (int64_values, present_bool)."""
    n = len(series)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
    present = is_present_series(series)
    out = np.zeros(n, dtype=np.int64)
    if not present.any():
        return out, present
    raw_text = series.astype(str).str.strip()
    valid_indices = np.flatnonzero(present)
    parsed = np.zeros(len(valid_indices), dtype=np.int64)
    valid_flags = np.ones(len(valid_indices), dtype=bool)
    for pos, row_idx in enumerate(valid_indices):
        token = raw_text.iat[int(row_idx)].split(".")[0].lower().replace("0x", "")
        try:
            parsed[pos] = int(token, 16)
        except ValueError:
            try:
                parsed[pos] = int(float(token))
            except ValueError:
                valid_flags[pos] = False
    out[valid_indices] = parsed
    if not valid_flags.all():
        present[valid_indices[~valid_flags]] = False
    return out, present


def timestamp_opt_to_tsval(series: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 32-bit TSval from raw 20-hex-char tcp.options.timestamp (080a...)."""
    n = len(series)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
    s = series.astype(str).str.strip().str.lower().str.replace("0x", "", regex=False)
    valid = is_present_series(series) & (s.str.len().to_numpy() == 20) & s.str.startswith("080a").to_numpy()
    out = np.zeros(n, dtype=np.int64)
    if valid.any():
        idxs = np.flatnonzero(valid)
        out[idxs] = np.asarray([int(s.iat[int(i)][4:12], 16) for i in idxs], dtype=np.int64)
    return out, valid


def _mod32_abs(a: np.ndarray | int, b: np.ndarray | int) -> np.ndarray:
    d = (a - b) % MOD32
    return np.minimum(d, MOD32 - d)


def _mod32_signed(a: np.ndarray | int, b: np.ndarray | int) -> np.ndarray:
    return ((a - b + MOD31) % MOD32) - MOD31


def infer_flow_direction_and_rel_counters(
    seq_raw: np.ndarray,
    ack_raw: np.ndarray,
    ack_flag: np.ndarray,
    *,
    anchor_search_limit: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Infer IP/port-free packet direction d_t in {+1, -1} and relative byte progress."""
    n = len(seq_raw)
    if n == 0:
        empty_i8 = np.zeros(0, dtype=np.int8)
        empty_i64 = np.zeros(0, dtype=np.int64)
        return empty_i8, empty_i64, empty_i64, empty_i64, empty_i64

    s_pos = int(seq_raw[0])
    s_neg: int | None = int(ack_raw[0]) if (ack_flag[0] != 0 and ack_raw[0] != 0) else None

    if s_neg is None:
        limit = min(n, max(1, int(anchor_search_limit)))
        for t in range(1, limit):
            if _mod32_abs(int(seq_raw[t]), s_pos) > (1 << 20):
                s_neg = int(seq_raw[t])
                break
            if ack_flag[t] != 0 and _mod32_abs(int(ack_raw[t]), (s_pos + 1) % MOD32) <= (1 << 16):
                if int(seq_raw[t]) != s_pos:
                    s_neg = int(seq_raw[t])
                    break

    if s_neg is None:
        d_hat = np.ones(n, dtype=np.int8)
        rel_seq = np.maximum(0, _mod32_signed(seq_raw, s_pos))
        rel_ack = np.zeros(n, dtype=np.int64)
    else:
        has_ack = ack_flag != 0
        dp = _mod32_abs(seq_raw, s_pos) + np.where(has_ack, _mod32_abs(ack_raw, s_neg), 0)
        dn = _mod32_abs(seq_raw, s_neg) + np.where(has_ack, _mod32_abs(ack_raw, s_pos), 0)
        d_hat = np.where(dp <= dn, 1, -1).astype(np.int8)
        own_anchor = np.where(d_hat == 1, s_pos, s_neg)
        peer_anchor = np.where(d_hat == 1, s_neg, s_pos)
        rel_seq = np.maximum(0, _mod32_signed(seq_raw, own_anchor))
        rel_ack = np.where(has_ack, np.maximum(0, _mod32_signed(ack_raw, peer_anchor)), 0)

    step_seq = np.zeros(n, dtype=np.int64)
    step_ack = np.zeros(n, dtype=np.int64)
    for side in (1, -1):
        pos = np.flatnonzero(d_hat == side)
        if len(pos) > 1:
            step_seq[pos[1:]] = np.maximum(0, rel_seq[pos[1:]] - rel_seq[pos[:-1]])
            step_ack[pos[1:]] = np.maximum(0, rel_ack[pos[1:]] - rel_ack[pos[:-1]])
    return d_hat, rel_seq, rel_ack, step_seq, step_ack


def compute_packet_relative_numerical_columns(
    df: pd.DataFrame,
    flow_col: str = "stream_id",
    *,
    anchor_search_limit: int = 32,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """Compute causal relative counter columns, informative packet mask, and direction sign."""
    n = len(df)
    if n == 0:
        return {}, np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int8)

    if "tcp.seq_raw" in df.columns:
        seq_raw, p_seq_raw = hex_col_to_int64(df["tcp.seq_raw"])
    elif "tcp.seq" in df.columns:
        seq_raw, p_seq_raw = hex_col_to_int64(df["tcp.seq"])
    else:
        seq_raw, p_seq_raw = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    p_seq = hex_col_to_int64(df["tcp.seq"])[1] if "tcp.seq" in df.columns else p_seq_raw

    if "tcp.ack_raw" in df.columns:
        ack_raw, p_ack_raw = hex_col_to_int64(df["tcp.ack_raw"])
    elif "tcp.ack" in df.columns:
        ack_raw, p_ack_raw = hex_col_to_int64(df["tcp.ack"])
    else:
        ack_raw, p_ack_raw = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    p_ack = hex_col_to_int64(df["tcp.ack"])[1] if "tcp.ack" in df.columns else p_ack_raw

    if "tcp.flags.ack" in df.columns:
        ack_flag, _ = hex_col_to_int64(df["tcp.flags.ack"])
    elif "tcp.flags" in df.columns:
        tcp_flags_int, _ = hex_col_to_int64(df["tcp.flags"])
        ack_flag = ((tcp_flags_int & 0x10) != 0).astype(np.int64)
    else:
        ack_flag = (ack_raw != 0).astype(np.int64)

    tcp_len, _ = hex_col_to_int64(df["tcp.len"]) if "tcp.len" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))
    ip_id, p_ipid = hex_col_to_int64(df["ip.id"]) if "ip.id" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))
    tsval, p_tsval = hex_col_to_int64(df["tcp.options.timestamp.tsval"]) if "tcp.options.timestamp.tsval" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))
    tsecr, p_tsecr = hex_col_to_int64(df["tcp.options.timestamp.tsecr"]) if "tcp.options.timestamp.tsecr" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))
    ts_opt, p_tsopt = timestamp_opt_to_tsval(df["tcp.options.timestamp"]) if "tcp.options.timestamp" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))
    sack_le, p_sle = hex_col_to_int64(df["tcp.options.sack_le"]) if "tcp.options.sack_le" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))
    sack_re, p_sre = hex_col_to_int64(df["tcp.options.sack_re"]) if "tcp.options.sack_re" in df.columns else (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool))

    rel_seq_all = np.zeros(n, dtype=np.float32)
    rel_ack_all = np.zeros(n, dtype=np.float32)
    step_seq_all = np.zeros(n, dtype=np.float32)
    step_ack_all = np.zeros(n, dtype=np.float32)
    rel_ipid_all = np.zeros(n, dtype=np.float32)
    rel_tsval_all = np.zeros(n, dtype=np.float32)
    rel_tsecr_all = np.zeros(n, dtype=np.float32)
    rel_tsopt_all = np.zeros(n, dtype=np.float32)
    rel_sack_off_all = np.zeros(n, dtype=np.float32)
    rel_sack_span_all = np.zeros(n, dtype=np.float32)
    dir_all = np.ones(n, dtype=np.int8)

    if flow_col in df.columns:
        flow_codes, _ = pd.factorize(df[flow_col].fillna("__MISSING_STREAM__").astype(str), sort=False)
    else:
        flow_codes = np.arange(n, dtype=np.int64)
    order = np.argsort(flow_codes, kind="mergesort")
    sorted_codes = flow_codes[order]
    splits = np.flatnonzero(np.diff(sorted_codes)) + 1
    groups = np.split(order, splits)

    for idx in groups:
        d_hat, r_seq, r_ack, st_seq, st_ack = infer_flow_direction_and_rel_counters(
            seq_raw[idx], ack_raw[idx], ack_flag[idx], anchor_search_limit=anchor_search_limit
        )
        dir_all[idx] = d_hat
        rel_seq_all[idx] = r_seq.astype(np.float32)
        rel_ack_all[idx] = r_ack.astype(np.float32)
        step_seq_all[idx] = st_seq.astype(np.float32)
        step_ack_all[idx] = st_ack.astype(np.float32)

        for side in (1, -1):
            sub = idx[d_hat == side]
            if not len(sub):
                continue
            sub_ipid = ip_id[sub]
            nz = p_ipid[sub] & (sub_ipid != 0)
            if nz.any():
                anchor_id = int(sub_ipid[np.flatnonzero(nz)[0]])
                delta_id = np.where(nz, (sub_ipid - anchor_id) % MOD16, 0)
                delta_id = np.where(delta_id > (MOD16 // 2), MOD16 - delta_id, delta_id)
                rel_ipid_all[sub] = delta_id.astype(np.float32)

            for arr, pres, target in (
                (tsval, p_tsval, rel_tsval_all),
                (tsecr, p_tsecr, rel_tsecr_all),
                (ts_opt, p_tsopt, rel_tsopt_all),
            ):
                valid_sub = sub[pres[sub]]
                if len(valid_sub):
                    anchor_ts = int(arr[valid_sub[0]])
                    dt = np.maximum(0, _mod32_signed(arr[valid_sub], anchor_ts))
                    target[valid_sub] = dt.astype(np.float32)

        valid_sle = idx[p_sle[idx]]
        if len(valid_sle):
            off = np.maximum(0, _mod32_signed(sack_le[valid_sle], ack_raw[valid_sle]))
            rel_sack_off_all[valid_sle] = off.astype(np.float32)
        valid_sre = idx[p_sre[idx]]
        if len(valid_sre):
            base_ref = np.where(p_sle[valid_sre], sack_le[valid_sre], ack_raw[valid_sre])
            span = np.maximum(0, _mod32_signed(sack_re[valid_sre], base_ref))
            rel_sack_span_all[valid_sre] = span.astype(np.float32)

    tls_present = np.zeros(n, dtype=bool)
    for col in df.columns:
        if isinstance(col, str) and (col in TLS_VISIBLE_CANDIDATES or col.startswith(("tls.record.", "tls.handshake."))):
            tls_present |= is_present_series(df[col])
    informative_mask = (tcp_len > 0) | tls_present

    overrides: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "tcp.seq": (rel_seq_all, p_seq),
        "tcp.seq_raw": (step_seq_all, p_seq_raw),
        "tcp.ack": (rel_ack_all, p_ack),
        "tcp.ack_raw": (step_ack_all, p_ack_raw),
        "ip.id": (rel_ipid_all, p_ipid),
        "tcp.options.timestamp": (rel_tsopt_all, p_tsopt),
        "tcp.options.timestamp.tsval": (rel_tsval_all, p_tsval),
        "tcp.options.timestamp.tsecr": (rel_tsecr_all, p_tsecr),
        "tcp.options.sack_le": (rel_sack_off_all, p_sle),
        "tcp.options.sack_re": (rel_sack_span_all, p_sre),
    }
    return overrides, informative_mask, dir_all


def fit_observed_log1p_stats(log_vals: np.ndarray, present: np.ndarray) -> Dict[str, float]:
    """Fit mean and lower-bounded std strictly on observed (`present == True`) log1p values."""
    mask = np.asarray(present, dtype=bool)
    if mask.any():
        obs = np.asarray(log_vals, dtype=np.float64)[mask]
        return {"mean": float(obs.mean()), "std": float(max(obs.std(), 0.01))}
    return {"mean": 0.0, "std": 1.0}


def standardize_observed_log1p(
    log_vals: np.ndarray,
    present: np.ndarray,
    stats: Mapping[str, float],
) -> np.ndarray:
    """Standardize observed log1p values into [-10, 10] and zero out absent entries."""
    mask = np.asarray(present, dtype=bool)
    mean_f = float(stats.get("mean", 0.0))
    std_f = float(max(float(stats.get("std", 1.0)), 0.01))
    arr = np.asarray(log_vals, dtype=np.float32)
    z = np.clip((arr - mean_f) / std_f, -10.0, 10.0)
    return np.where(mask, z, 0.0).astype(np.float32)
