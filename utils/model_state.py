from __future__ import annotations

from typing import Any, Dict


def adapt_gat_state_keys(state_dict: Dict[str, Any], model_state: Dict[str, Any]) -> Dict[str, Any]:
    """Adapt PyG GATConv linear parameter names across PyG versions."""
    out = dict(state_dict)
    model_keys = set(model_state.keys())
    for key in list(out.keys()):
        if ".lin_src.weight" in key:
            lin_key = key.replace(".lin_src.weight", ".lin.weight")
            if lin_key in model_keys and lin_key not in out:
                out[lin_key] = out[key]
    for key in list(out.keys()):
        if ".lin.weight" in key:
            src_key = key.replace(".lin.weight", ".lin_src.weight")
            dst_key = key.replace(".lin.weight", ".lin_dst.weight")
            if src_key in model_keys and src_key not in out:
                out[src_key] = out[key]
            if dst_key in model_keys and dst_key not in out:
                out[dst_key] = out[key]
    return out
