from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml

from models.FieldEmbedding import FieldEmbedding
from models.ProtocolTreeGAttention_le import (
    ClassBalancedFocalLoss,
    build_stabilized_adamw_groups,
)
from models.SparseProtocolTreeGAttention import SparseHierarchicalMoE
from ngi_e2e_full_pipeline import (
    E2EConfig,
    LiteJointProjector,
    build_distilled_dataloaders,
    build_ptgd_from_ngi,
    initialize_lite_from_distilled,
)
from ssl_distill_comparison import initialize_distilled_from_full_channel_projection
from utils.flow_counter_normalizer import (
    compute_packet_relative_numerical_columns,
    fit_observed_log1p_stats,
    standardize_observed_log1p,
)
from utils.model_ready_cache import build_canonical_store, build_ready_store
from utils.ssl_augment import apply_node_feature_mask


def _write_synthetic_ptt_v2_fixture(tmp_path: Path):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    fields_cfg = {
        "field_embedding_config": {
            "ip.len": {"type": "numerical", "embedding_dim": 16},
            "ip.ttl": {"type": "categorical", "embedding_dim": 16},
            "tcp.flags": {"type": "categorical", "embedding_dim": 16},
            "tcp.len": {"type": "numerical", "embedding_dim": 16},
            "tcp.seq": {"type": "numerical", "embedding_dim": 16},
            "tcp.ack": {"type": "numerical", "embedding_dim": 16},
            "tcp.options.mss_val": {"type": "numerical", "embedding_dim": 16},
            "tcp.options.timestamp.tsval": {"type": "numerical", "embedding_dim": 16},
            "tcp.options.timestamp.tsecr": {"type": "numerical", "embedding_dim": 16},
            "tls.record.content_type": {"type": "categorical", "embedding_dim": 16},
            "tls.record.length": {"type": "numerical", "embedding_dim": 16},
            "tls.handshake.type": {"type": "categorical", "embedding_dim": 16},
            "tls.handshake.extensions_server_name_len": {"type": "numerical", "embedding_dim": 16},
        }
    }
    config_path = cfg_dir / "fields.yaml"
    config_path.write_text(yaml.safe_dump(fields_cfg), encoding="utf-8")

    dataset_name = "synth_v2"
    ds_dir = tmp_path / "data" / "datasets_split" / dataset_name
    vocab_dir = tmp_path / "data" / "vocabs"
    vocab_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "ip.ttl": {"64": 1, "128": 2},
        "tcp.flags": {"0x0002": 1, "0x0012": 2, "0x0010": 3, "0x0018": 4},
        "tls.record.content_type": {"22": 1, "23": 2},
        "tls.handshake.type": {"1": 1, "2": 2},
    }
    vocab_path = vocab_dir / f"{dataset_name}_vocabs.yaml"
    vocab_path.write_text(yaml.safe_dump(vocab), encoding="utf-8")

    def make_split_rows(split_tag: str, n_flows: int) -> pd.DataFrame:
        rows = []
        for f_idx in range(n_flows):
            cls_name = "app_alpha" if (f_idx % 2 == 0) else "app_beta"
            fid = f"{split_tag}_flow_{f_idx}"
            base_seq_c = 1_000_000 + f_idx * 5000
            base_seq_s = 9_000_000 + f_idx * 7000
            specs = [
                ("0x0002", 0, base_seq_c, 0, "1460" if cls_name == "app_alpha" else "1360", "1000", "0", "", "", "", ""),
                ("0x0012", 0, base_seq_s, base_seq_c + 1, "1440", "5000", "1000", "", "", "", ""),
                ("0x0010", 0, base_seq_c + 1, base_seq_s + 1, "", "1010", "5000", "", "", "", ""),
                (
                    "0x0018",
                    512 if cls_name == "app_alpha" else "256",
                    base_seq_c + 1,
                    base_seq_s + 1,
                    "",
                    "1020",
                    "5000",
                    "22",
                    "507" if cls_name == "app_alpha" else "251",
                    "1",
                    "14" if cls_name == "app_alpha" else "22",
                ),
                (
                    "0x0018",
                    1200 if cls_name == "app_alpha" else 640,
                    base_seq_s + 1,
                    base_seq_c + 513,
                    "",
                    "5030",
                    "1020",
                    "22",
                    "1195" if cls_name == "app_alpha" else "635",
                    "2",
                    "",
                ),
                ("0x0010", 0, base_seq_c + 513, base_seq_s + 1201, "", "1040", "5030", "", "", "", ""),
            ]
            for p_idx, (
                flags,
                tcp_len,
                seq_v,
                ack_v,
                mss_v,
                tsval_v,
                tsecr_v,
                tls_ct,
                tls_len,
                hs_t,
                sni_len,
            ) in enumerate(specs):
                tlen_int = int(tcp_len)
                rows.append(
                    {
                        "label": cls_name,
                        "stream_id": fid,
                        "packet_idx": p_idx,
                        "ip.len": str(40 + tlen_int),
                        "ip.ttl": "64" if p_idx in (0, 2, 3, 5) else "128",
                        "tcp.flags": flags,
                        "tcp.len": str(tlen_int),
                        "tcp.seq": str(seq_v),
                        "tcp.ack": str(ack_v),
                        "tcp.options.mss_val": mss_v,
                        "tcp.options.timestamp.tsval": tsval_v,
                        "tcp.options.timestamp.tsecr": tsecr_v,
                        "tls.record.content_type": tls_ct,
                        "tls.record.length": tls_len,
                        "tls.handshake.type": hs_t,
                        "tls.handshake.extensions_server_name_len": sni_len,
                    }
                )
        return pd.DataFrame(rows)

    ds_dir.mkdir(parents=True, exist_ok=True)
    make_split_rows("tr", 8).to_csv(ds_dir / "train_set.csv", index=False)
    make_split_rows("va", 4).to_csv(ds_dir / "validation_set.csv", index=False)
    make_split_rows("te", 4).to_csv(ds_dir / "test_set.csv", index=False)
    return config_path, vocab_path, tmp_path / "data", dataset_name


def test_m1_causal_relative_counters_and_presence_embedding(tmp_path: Path):
    # Note: csv values are hex-encoded in tshark extraction (4294967290 = 0xfffffffa, 4294967291 = 0xfffffffb, 120 = 0x78)
    df = pd.DataFrame(
        [
            {"stream_id": "f0", "tcp.flags": "0x0002", "tcp.seq": "0xfffffffa", "tcp.ack": "0x0", "tcp.len": "0x0", "tls.record.content_type": ""},
            {"stream_id": "f0", "tcp.flags": "0x0012", "tcp.seq": "0x000c3500", "tcp.ack": "0xfffffffb", "tcp.len": "0x0", "tls.record.content_type": ""},
            {"stream_id": "f0", "tcp.flags": "0x0018", "tcp.seq": "0x00000004", "tcp.ack": "0x000c3501", "tcp.len": "0x78", "tls.record.content_type": "22"},
            {"stream_id": "f0", "tcp.flags": "0x0010", "tcp.seq": "0x0000007c", "tcp.ack": "0x000c3501", "tcp.len": "0x0", "tls.record.content_type": ""},
        ]
    )
    overrides, informative_mask, packet_dir = compute_packet_relative_numerical_columns(
        df,
        flow_col="stream_id",
    )
    assert packet_dir.tolist() == [1, -1, 1, 1]
    rel_seq, pres_seq = overrides["tcp.seq"]
    assert np.isclose(rel_seq[0], 0.0)
    assert np.isclose(rel_seq[1], 0.0)
    assert np.isclose(rel_seq[2], 10.0)
    assert np.isclose(rel_seq[3], 130.0)
    assert informative_mask.tolist() == [False, False, True, False]

    log_seq = np.log1p(rel_seq)
    stats = fit_observed_log1p_stats(log_seq, pres_seq)
    z = standardize_observed_log1p(log_seq, pres_seq, stats)
    assert z.shape == (4,)

    cfg_p = tmp_path / "f.yaml"
    voc_p = tmp_path / "v.yaml"
    cfg_p.write_text(
        yaml.safe_dump({"field_embedding_config": {"tcp.len": {"type": "numerical", "embedding_dim": 16}}}),
        encoding="utf-8",
    )
    voc_p.write_text(yaml.safe_dump({}), encoding="utf-8")
    fe = FieldEmbedding(str(cfg_p), str(voc_p), numerical_mode="presence_norm_v2")
    pair = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.5, 1.0]], dtype=torch.float32)
    emb = fe({"tcp.len": pair})["tcp.len"]
    assert emb.shape == (3, 16)
    assert not torch.allclose(emb[0], emb[1])


def test_m1_m2_m3_m4_csv_npz_parity_and_full_distilled_lite_projection(tmp_path: Path):
    config_path, vocab_path, data_root, dataset_name = _write_synthetic_ptt_v2_fixture(tmp_path)
    cache_root = tmp_path / "cache"
    ds_dir = data_root / "datasets_split" / dataset_name
    fields_list = list(yaml.safe_load(config_path.read_text(encoding="utf-8"))["field_embedding_config"].keys())
    canonical_dir = build_canonical_store(
        dataset_name=dataset_name,
        split_paths={
            "train": ds_dir / "train_set.csv",
            "validation": ds_dir / "validation_set.csv",
            "test": ds_dir / "test_set.csv",
        },
        config_path=config_path,
        vocab_path=vocab_path,
        field_names=fields_list,
        label_names=["app_alpha", "app_beta"],
        cache_root=cache_root,
        use_port=False,
        counter_mode="flow_relative_v2",
    )
    ready_dir = build_ready_store(
        canonical_dir=canonical_dir,
        packets_per_flow=6,
        selection_policy="first_n",
        numerical_mode="presence_norm_v2",
    )

    common_kwargs = dict(
        dataset_name=dataset_name,
        root_path=str(data_root),
        config_path=str(config_path),
        vocab_path_override=str(vocab_path),
        require_data_quality_audit=False,
        enabled_layers=("ip", "tcp", "tls"),
        drop_field_names=(),
        topk_per_expert=2,
        flow_micro_packets_per_flow=6,
        flow_macro_flows_per_batch=4,
        enable_dynamic_flow_working_set=False,
        counter_mode="flow_relative_v2",
        numerical_mode="presence_norm_v2",
        ssl_mask_semantics="explicit_token",
        ptg_root_mode="expert_subtree_root_v2",
        sink_in_readout=False,
        enforce_physical_only_batch=True,
        ngi_salience_mode="physical_temp_ngi_v2",
        flow_readout_mode="direction_5view_v2",
        flow_loss_mode="class_balanced_focal",
        informative_packet_aux_weight=0.25,
        teacher_hidden_dim=32,
        student_hidden_dim=16,
        num_heads=4,
        num_workers=0,
    )
    cfg_npz = E2EConfig(
        dataset_backend="npz",
        model_ready_cache_path=str(ready_dir),
        model_ready_cache_root=str(cache_root),
        **common_kwargs,
    )
    cfg_csv = E2EConfig(
        dataset_backend="csv",
        **common_kwargs,
    )
    ds_npz, tr_npz, va_npz, _, n_cls = build_distilled_dataloaders(cfg_npz, distilled_spec_path=None)
    ds_csv, _, va_csv, _, _ = build_distilled_dataloaders(cfg_csv, distilled_spec_path=None)

    for exp_name, expected_root in [
        ("ip", "ip"),
        ("tcp_core", "tcp"),
        ("tcp_options", "tcp.options"),
        ("tls_record", "tls.record"),
        ("tls_handshake", "tls.handshake"),
    ]:
        g = ds_npz.expert_graphs[exp_name]
        assert "root" not in g["all_nodes"]
        assert "tls" not in g["all_nodes"]
        assert expected_root in g["all_nodes"]
        assert g["node_roles"]["__VIRTUAL_SINK__"] == "sink"
        assert g["all_nodes"].index("__VIRTUAL_SINK__") not in g["readout_node_indices"]
        assert g["topology_hash"] == ds_csv.expert_graphs[exp_name]["topology_hash"]

    batch_npz = next(iter(va_npz))
    batch_csv = next(iter(va_csv))
    for exp_name in ds_npz.expert_graphs:
        d_obj = batch_npz[exp_name]
        assert not hasattr(d_obj, "__VIRTUAL_SINK__")
        assert not hasattr(d_obj, "root")
        assert not hasattr(d_obj, "tcp.options")

    assert torch.equal(batch_npz["packet_dir"], batch_csv["packet_dir"])
    assert torch.equal(batch_npz["informative_mask"], batch_csv["informative_mask"])
    assert torch.allclose(batch_npz["tcp_core"]["tcp.seq"], batch_csv["tcp_core"]["tcp.seq"], atol=1e-5)

    full_model = SparseHierarchicalMoE(
        config_path=str(config_path),
        vocab_path=str(vocab_path),
        num_classes=n_cls,
        expert_graph_info=ds_npz.expert_graphs,
        hidden_dim=32,
        num_heads=4,
        ssl_mask_semantics="explicit_token",
        numerical_mode="presence_norm_v2",
        ngi_salience_mode="physical_temp_ngi_v2",
        flow_readout_mode="direction_5view_v2",
        max_packets_per_flow=6,
        sparse_mask_mode="presence_mask",
        sparse_dispatch_mode="grouped",
    )
    full_model.train()
    aug_batch, _ = apply_node_feature_mask(
        batch_npz,
        mask_ratio=0.5,
        mask_semantics="explicit_token",
    )
    logits_aug, _, z_aug = full_model(aug_batch, return_packet_repr=True)
    assert logits_aug.shape == (batch_npz["flow_ids"].size(0), n_cls)
    assert z_aug.shape == (batch_npz["flow_ids"].size(0), 32)

    param_groups = build_stabilized_adamw_groups(
        full_model.named_parameters(),
        base_lr=5e-4,
        weight_decay=1e-4,
        router_lr_multiplier=0.4,
        no_decay_gates=True,
    )
    assert any(g["weight_decay"] == 0.0 and np.isclose(g["lr"], 5e-4 * 0.4) for g in param_groups)

    logits, step_gates = full_model(batch_npz)
    fids = batch_npz["flow_ids"]
    first_flow_mask = fids == fids[0]
    assert torch.allclose(
        logits[first_flow_mask],
        logits[first_flow_mask][0].unsqueeze(0).expand_as(logits[first_flow_mask]),
    )

    alpha = ClassBalancedFocalLoss.compute_alpha_from_flow_labels(
        ds_npz.flow_ids,
        ds_npz.labels,
        n_cls,
    )
    cb_loss_fn = ClassBalancedFocalLoss(alpha=alpha, gamma=1.5)
    u_fids, inv = torch.unique(fids, sorted=True, return_inverse=True)
    first_idx = torch.zeros_like(u_fids)
    for idx_u in range(u_fids.numel()):
        first_idx[idx_u] = torch.nonzero(inv == idx_u, as_tuple=False)[0, 0]
    flow_y = batch_npz["ip"].y[first_idx]
    flow_logits = logits[first_idx]
    total_loss = (
        cb_loss_fn(flow_logits, flow_y)
        + 0.25 * full_model.compute_informative_packet_aux_loss(
            batch_npz["ip"].y,
            batch_npz["informative_mask"],
            loss_fn=cb_loss_fn,
        )
        + full_model.compute_router_anticollapse_loss(
            z_weight=0.005,
            floor_weight=0.20,
            floor_tau=0.25,
        )
        + 2e-5 * full_model.compute_field_gate_entropy(step_gates)
    )
    total_loss.backward()

    fi_reports = full_model.get_feature_importance()
    ngi_rows = []
    for exp_name, df_exp in fi_reports.items():
        feats = set(df_exp["feature_name"].astype(str).tolist())
        assert "__VIRTUAL_SINK__" not in feats
        assert "root" not in feats
        assert "tcp.options" not in feats
        assert np.isclose(df_exp["importance_score"].sum(), 1.0, atol=1e-4)
        tmp_df = df_exp.copy()
        tmp_df.insert(0, "expert_name", exp_name)
        ngi_rows.append(tmp_df)

    ngi_csv = tmp_path / "ngi.csv"
    pd.concat(ngi_rows, ignore_index=True).to_csv(ngi_csv, index=False)
    ptgd_json, _ = build_ptgd_from_ngi(cfg_npz, ngi_csv_path=ngi_csv, out_dir=tmp_path / "ptgd")
    ds_dist, _, _, _, _ = build_distilled_dataloaders(cfg_npz, distilled_spec_path=str(ptgd_json))

    dist_model = SparseHierarchicalMoE(
        config_path=str(config_path),
        vocab_path=str(vocab_path),
        num_classes=n_cls,
        expert_graph_info=ds_dist.expert_graphs,
        hidden_dim=16,
        num_heads=4,
        ssl_mask_semantics="explicit_token",
        numerical_mode="presence_norm_v2",
        ngi_salience_mode="physical_temp_ngi_v2",
        flow_readout_mode="direction_5view_v2",
        max_packets_per_flow=6,
    )
    proj_stats = initialize_distilled_from_full_channel_projection(dist_model, full_model)
    assert len(proj_stats["selected_flow_pool_channels"]) == 8

    lite_model = SparseHierarchicalMoE(
        config_path=str(config_path),
        vocab_path=str(vocab_path),
        num_classes=n_cls,
        expert_graph_info=ds_dist.expert_graphs,
        hidden_dim=12,
        num_heads=4,
        ssl_mask_semantics="explicit_token",
        numerical_mode="presence_norm_v2",
        ngi_salience_mode="physical_temp_ngi_v2",
        flow_readout_mode="direction_5view_v2",
        max_packets_per_flow=6,
    )
    lite_proj = LiteJointProjector(list(lite_model.gnn_expert_names), 12, 16)
    lite_stats = initialize_lite_from_distilled(lite_model, dist_model, lite_proj)
    assert len(lite_stats["selected_flow_pool_channels"]) == 6

    # Standalone PTT family loader + CPU benchmark config round-trip parity
    from cpu_sparse_moe_benchmark import CPUSparseMoEConfig, make_cpu_e2e_cfg
    from utils.ptt_family_loader import load_ptt_family_sparse_model

    lite_ckpt = tmp_path / "lite_deploy.pth"
    torch.save({"model_state_dict": lite_model.state_dict()}, lite_ckpt)
    loaded_lite, ckpt_meta = load_ptt_family_sparse_model(
        e2e_cfg=cfg_npz,
        dataset_obj=ds_dist,
        num_classes=n_cls,
        ckpt_path=lite_ckpt,
        device=torch.device("cpu"),
        fallback_hidden_dim=12,
    )
    assert ckpt_meta["inferred_numerical_mode"] == "presence_norm_v2"
    assert ckpt_meta["inferred_flow_readout_mode"] == "direction_5view_v2"
    lite_model.eval()
    loaded_lite.eval()
    _, _, va_dist, _, _ = build_distilled_dataloaders(cfg_npz, distilled_spec_path=str(ptgd_json))
    b_dist = next(iter(va_dist))
    with torch.no_grad():
        assert torch.allclose(lite_model(b_dist)[0], loaded_lite(b_dist)[0], atol=1e-6)

    cpu_cfg = CPUSparseMoEConfig(
        counter_mode="flow_relative_v2",
        numerical_mode="presence_norm_v2",
        ptg_root_mode="expert_subtree_root_v2",
        sink_in_readout=False,
        enforce_physical_only_batch=True,
        flow_readout_mode="direction_5view_v2",
    )
    cpu_e2e = make_cpu_e2e_cfg(cpu_cfg, 16)
    assert cpu_e2e.counter_mode == "flow_relative_v2"
    assert cpu_e2e.ptg_root_mode == "expert_subtree_root_v2"
    assert cpu_e2e.flow_readout_mode == "direction_5view_v2"

    # Active-only field-embedder pruning eliminates unreferenced PTG-D field embedders with bit-exact forward parity
    pruned_lite = SparseHierarchicalMoE(
        config_path=str(config_path),
        vocab_path=str(vocab_path),
        num_classes=n_cls,
        expert_graph_info=ds_dist.expert_graphs,
        hidden_dim=12,
        num_heads=4,
        ssl_mask_semantics="explicit_token",
        numerical_mode="presence_norm_v2",
        ngi_salience_mode="physical_temp_ngi_v2",
        flow_readout_mode="direction_5view_v2",
        max_packets_per_flow=6,
        prune_unused_field_embedders=True,
    )
    pruned_keys = set(pruned_lite.state_dict().keys())
    pruned_lite.load_state_dict({k: v for k, v in lite_model.state_dict().items() if k in pruned_keys}, strict=True)
    pruned_lite.eval()
    assert sum(p.numel() for p in pruned_lite.parameters()) < sum(p.numel() for p in lite_model.parameters())
    with torch.no_grad():
        assert torch.equal(lite_model(b_dist)[0], pruned_lite(b_dist)[0])


def test_ptt_v2_yaml_profile_resolution():
    from utils.u1_config_resolver import resolve_u1_settings

    repo_root = Path(__file__).resolve().parents[1]
    v2_yaml = repo_root / "configs" / "unified_cross_dataset_ptt_v2_config.yaml"
    assert v2_yaml.is_file()
    resolved = resolve_u1_settings(
        u1_config_path=v2_yaml,
        dataset_name="cstnet_tls_1.3_tls_core_v2",
        require_audit_override=False,
        allow_missing_view_manifest=True,
    )
    s = resolved["settings"]
    assert resolved["profile_id"] == "PTT-v2-Unified"
    assert s["counter_mode"] == "flow_relative_v2"
    assert s["numerical_mode"] == "presence_norm_v2"
    assert s["ssl_mask_semantics"] == "explicit_token"
    assert s["ptg_root_mode"] == "expert_subtree_root_v2"
    assert s["sink_in_readout"] is False
    assert s["enforce_physical_only_batch"] is True
    assert s["ngi_salience_mode"] == "physical_temp_ngi_v2"
    assert s["optimizer_no_decay_gates"] is True
    assert np.isclose(s["stage_b_gate_lr_multiplier"], 0.4)
    assert s["flow_readout_mode"] == "direction_5view_v2"
    assert s["prune_unused_field_embedders"] is True
    assert s["flow_loss_mode"] == "class_balanced_focal"
    assert np.isclose(s["lite_joint_kd_alpha"], 0.50)
    assert np.isclose(s["lite_joint_l2_lr"], 4e-4)



