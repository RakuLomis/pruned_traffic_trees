from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import pytest
import torch
import yaml

import cpu_sparse_moe_benchmark as cpu_bench
import eval_sparse_moe_v0 as ptt_eval
import ngi_e2e_full_pipeline as e2e
import run_u1_experiment as u1_cli
from models.SparseProtocolTreeGAttention import SparseHierarchicalMoE
from utils.dataset_quality import sha256_file
from utils.model_ready_cache import build_canonical_store, build_ready_store
from utils.u1_config_resolver import DEFAULT_U1_CONFIG_PATH, load_u1_yaml, resolve_u1_settings


REPO_ROOT = Path(__file__).resolve().parents[1]


def _create_synthetic_u1_workspace(tmp_path: Path) -> Tuple[Path, Path, Path, Path]:
    """Create a complete synthetic dataset + D2 view manifest + NPZ ready cache."""
    data_root = tmp_path / "data" / "processed"
    dataset_name = "cstnet_tls_1.3_tls_core_v2"
    split_dir = data_root / "datasets_split" / dataset_name
    split_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    labels = ["gitlab.com", "ieee.org", "mozilla.org"]
    for flow_idx in range(6):
        label = labels[flow_idx % len(labels)]
        for pkt_idx in range(3):
            rows.append(
                {
                    "label": label,
                    "stream_id": f"flow_{flow_idx}",
                    "ip.len": str(60 + 10 * pkt_idx + flow_idx),
                    "ip.ttl": "64",
                    "ip.id": str(1000 + flow_idx * 10 + pkt_idx),
                    "tcp.len": str(20 * pkt_idx),
                    "tcp.window_size_value": "512",
                    "tcp.options.mss_val": "1460" if pkt_idx == 0 else None,
                    "tls.record.content_type": "22" if pkt_idx < 2 else "23",
                    "tls.record.length": str(120 + pkt_idx * 30),
                    "tls.handshake.type": "1" if pkt_idx == 0 else ("2" if pkt_idx == 1 else None),
                    "tls.handshake.version": "0303" if pkt_idx < 2 else None,
                    "tls.handshake.extensions_server_name": label,
                }
            )
    full_df = pd.DataFrame(rows)
    split_paths: Dict[str, Path] = {}
    for split_name in ("train", "validation", "test"):
        csv_path = split_dir / f"{split_name}_set.csv"
        full_df.to_csv(csv_path, index=False)
        split_paths[split_name] = csv_path

    include_fields = [
        "ip.len",
        "ip.ttl",
        "ip.id",
        "tcp.len",
        "tcp.window_size_value",
        "tcp.options.mss_val",
        "tls.record.content_type",
        "tls.record.length",
        "tls.handshake.type",
        "tls.handshake.version",
    ]
    real_model_cfg = yaml.safe_load(
        (REPO_ROOT / "Data" / "fields_embedding_configs_v1.yaml").read_text(encoding="utf-8")
    )["field_embedding_config"]
    field_cfg_obj = {
        "field_embedding_config": {
            field: real_model_cfg[field]
            for field in include_fields
        }
    }
    vocab_obj = {
        "tls.record.content_type": {"__OOV__": 0, "22": 1, "23": 2},
        "tls.handshake.type": {"__OOV__": 0, "1": 1, "2": 2},
        "tls.handshake.version": {"__OOV__": 0, "303": 1},
    }

    view_dir = data_root / "reports" / f"{dataset_name}_ablation_views"
    view_dir.mkdir(parents=True, exist_ok=True)
    field_cfg_path = view_dir / "D2_field_config.yaml"
    vocab_path = view_dir / "D2_vocabs.yaml"
    field_cfg_path.write_text(yaml.safe_dump(field_cfg_obj, sort_keys=False), encoding="utf-8")
    vocab_path.write_text(yaml.safe_dump(vocab_obj, sort_keys=False), encoding="utf-8")

    # Simulate a manifest whose recorded path string came from another directory/machine
    # to verify portable sibling resolution + SHA-256 verification.
    d2_manifest = {
        "view_id": "D2",
        "base_dataset": dataset_name,
        "include_field_names": include_fields,
        "include_label_names": sorted(labels),
        "vocab_path": "relative_or_foreign/D2_vocabs.yaml",
        "vocab_filename": "D2_vocabs.yaml",
        "vocabulary_fingerprint": {
            "sha256": sha256_file(vocab_path),
            "size_bytes": vocab_path.stat().st_size,
        },
        "field_config_path": "relative_or_foreign/D2_field_config.yaml",
        "field_config_filename": "D2_field_config.yaml",
        "field_config_fingerprint": {
            "sha256": sha256_file(field_cfg_path),
            "size_bytes": field_cfg_path.stat().st_size,
        },
        "gates": {
            "all_fields_present": True,
            "zero_flow_overlap": True,
            "label_coverage": True,
            "train_all_empty_fields_removed": True,
            "train_oov_zero": True,
            "tls_eval_oov_within_5pct": True,
        },
        "all_gates_pass": True,
    }
    manifest_path = view_dir / "D2_manifest.json"
    manifest_path.write_text(json.dumps(d2_manifest, indent=2), encoding="utf-8")

    cache_root = data_root / "model_ready_cache"
    effective_fields_no_ipid = [f for f in include_fields if f != "ip.id"]
    canonical_dir = build_canonical_store(
        dataset_name=dataset_name,
        split_paths=split_paths,
        config_path=field_cfg_path,
        vocab_path=vocab_path,
        field_names=effective_fields_no_ipid,
        label_names=sorted(labels),
        cache_root=cache_root,
        use_port=False,
    )
    ready_dir = build_ready_store(canonical_dir, packets_per_flow=32)
    return data_root, view_dir, cache_root, ready_dir


def test_p0_1_u1_resolver_and_stage_snapshots(tmp_path: Path) -> None:
    data_root, view_dir, cache_root, _ = _create_synthetic_u1_workspace(tmp_path)
    out_root = tmp_path / "outputs"

    resolved_cstnet = resolve_u1_settings(
        u1_config_path=REPO_ROOT / DEFAULT_U1_CONFIG_PATH,
        dataset_name="cstnet_tls_1.3",
        data_root_override=data_root,
        view_dir_override=view_dir,
        ready_cache_root_override=cache_root,
        output_root_override=out_root,
    )
    s = resolved_cstnet["settings"]
    assert s["dataset_name"] == "cstnet_tls_1.3_tls_core_v2"
    assert s["dataset_backend"] == "npz"
    assert s["stage_a_training_precision"] == "bf16"
    assert s["enable_dynamic_flow_working_set"] is True
    assert s["stage_a_checkpoint_every_n_epochs"] == 1
    assert s["require_data_quality_audit"] is True
    assert "ip.id" in s["drop_field_names"]
    assert "tls.handshake.extensions_server_name" in s["drop_field_names"]
    assert s["include_label_names"] == ["gitlab.com", "ieee.org", "mozilla.org"]
    assert Path(s["vocab_path_override"]).name == "D2_vocabs.yaml"
    assert s["fixed_lite_d_lite"] == 20
    assert s["fixed_lite_lambda_emb"] == 0.0
    assert s["lite_joint_kd_alpha"] == pytest.approx(0.10)
    assert s["eval_every_n_epochs"] == 1
    assert s["stage_a_epochs"] == 100
    assert s["phase3_stage_a_epochs"] == 0
    assert s["stage_a_layer_pairs"][0]["experts"] == ["tcp_core", "tls_record"]

    # CipherSpectrum retains ip.id and uses paper default lambda_KD = 0.05
    resolved_cipher = resolve_u1_settings(
        u1_config_path=REPO_ROOT / DEFAULT_U1_CONFIG_PATH,
        dataset_name="CipherSpectrum",
        require_audit_override=False,
        allow_missing_view_manifest=True,
    )
    sc = resolved_cipher["settings"]
    assert sc["dataset_name"] == "CipherSpectrum_tls_core_v2"
    assert "ip.id" not in sc["drop_field_names"]
    assert sc["lite_joint_kd_alpha"] == pytest.approx(0.05)

    # Verify stage snapshot export via unified CLI
    run_roots = u1_cli.main(
        [
            "snapshots",
            "--u1-config",
            (REPO_ROOT / DEFAULT_U1_CONFIG_PATH).as_posix(),
            "--dataset",
            "cstnet_tls_1.3_tls_core_v2",
            "--data-root",
            data_root.as_posix(),
            "--view-dir",
            view_dir.as_posix(),
            "--ready-cache-root",
            cache_root.as_posix(),
            "--output-root",
            out_root.as_posix(),
        ]
    )
    assert len(run_roots) == 1
    snap_dir = run_roots[0] / "config_snapshots"
    for expected in (
        "u1_resolved_master.json",
        "phase0_full_config.json",
        "phase2_ptgd_config.json",
        "phase3_distilled_config.json",
        "phase4_lite_config.json",
        "snapshots_manifest.json",
    ):
        assert (snap_dir / expected).is_file()


def test_p0_2_restored_matrices_and_no_hardcoded_drive_paths(tmp_path: Path) -> None:
    cstnet_matrix_path = REPO_ROOT / "configs" / "cstnet_tls_core_v2_experiment_matrix.yaml"
    cipher_matrix_path = REPO_ROOT / "configs" / "cipherspectrum_tls_core_v2_experiment_matrix.yaml"
    u1_path = REPO_ROOT / "configs" / "unified_cross_dataset_u1_config.yaml"

    for cfg_file in (cstnet_matrix_path, cipher_matrix_path, u1_path):
        assert cfg_file.is_file()
        text = cfg_file.read_text(encoding="utf-8")
        assert "F:/" not in text and "F:\\" not in text
        assert "E:/" not in text and "E:\\" not in text

    cstnet_matrix = yaml.safe_load(cstnet_matrix_path.read_text(encoding="utf-8"))
    assert len(cstnet_matrix["common_23_labels"]) == 23
    assert "D2" in cstnet_matrix["views"]
    u1_obj = load_u1_yaml(u1_path)
    assert Path(u1_obj["paths"]["data_root"]).as_posix() == "data/processed"


def test_p0_3_csv_and_npz_parity_across_full_and_ptgd(tmp_path: Path) -> None:
    data_root, view_dir, cache_root, _ = _create_synthetic_u1_workspace(tmp_path)
    resolved = resolve_u1_settings(
        u1_config_path=REPO_ROOT / DEFAULT_U1_CONFIG_PATH,
        dataset_name="cstnet_tls_1.3_tls_core_v2",
        data_root_override=data_root,
        view_dir_override=view_dir,
        ready_cache_root_override=cache_root,
        output_root_override=tmp_path / "outputs",
        extra_overrides={"num_workers": 0, "persistent_workers": False},
    )
    npz_cfg = e2e.build_cfg(dict(resolved["settings"], dataset_backend="npz"))
    csv_cfg = e2e.build_cfg(dict(resolved["settings"], dataset_backend="csv"))

    # Compile a real TopK+k PTG-D spec via build_ptgd_from_ngi (tested in pure schema mode)
    ngi_csv = tmp_path / "ngi_report.csv"
    pd.DataFrame(
        [
            {"expert_name": "ip", "feature_name": "ip.len", "importance_score": 0.9},
            {"expert_name": "tcp_core", "feature_name": "tcp.len", "importance_score": 0.8},
            {"expert_name": "tcp_options", "feature_name": "tcp.options.mss_val", "importance_score": 0.7},
            {"expert_name": "tls_record", "feature_name": "tls.record.content_type", "importance_score": 0.95},
            {"expert_name": "tls_handshake", "feature_name": "tls.handshake.type", "importance_score": 0.85},
        ]
    ).to_csv(ngi_csv, index=False)
    ptgd_cfg = e2e.build_cfg(dict(resolved["settings"], topk_per_expert=1))
    ptgd_spec_path, _ = e2e.build_ptgd_from_ngi(ptgd_cfg, ngi_csv, tmp_path / "ptgd")

    for spec in (None, str(ptgd_spec_path)):
        npz_ds, _, _, npz_test_loader, npz_classes = e2e.build_distilled_dataloaders(npz_cfg, spec)
        csv_ds, _, _, csv_test_loader, csv_classes = e2e.build_distilled_dataloaders(csv_cfg, spec)
        assert npz_classes == csv_classes == 3
        assert "ip.id" not in npz_ds.expert_graphs["ip"]["real_nodes"]
        assert "ip.id" not in csv_ds.expert_graphs["ip"]["real_nodes"]

        npz_batch = next(iter(npz_test_loader))
        csv_batch = next(iter(csv_test_loader))
        assert torch.equal(npz_batch["flow_ids"], csv_batch["flow_ids"])
        assert torch.equal(npz_batch["expert_presence_mask"], csv_batch["expert_presence_mask"])

        torch.manual_seed(123)
        model = SparseHierarchicalMoE(
            config_path=npz_cfg.config_path,
            vocab_path=npz_cfg.vocab_path_override,
            num_classes=npz_classes,
            expert_graph_info=npz_ds.expert_graphs,
            use_flow_features=False,
            num_flow_features=0,
            hidden_dim=16,
            num_heads=4,
            dropout_rate=0.0,
            sparse_mask_mode="presence_mask",
            sparse_dispatch_mode="grouped",
            always_keep_experts=["ip", "tcp_core"],
        )
        model.eval()
        with torch.no_grad():
            logits_npz, _ = model(npz_batch)
            logits_csv, _ = model(csv_batch)
        assert torch.allclose(logits_npz, logits_csv, atol=1e-6)


def test_p0_4_three_model_standalone_eval_and_cpu_benchmark(tmp_path: Path) -> None:
    data_root, view_dir, cache_root, _ = _create_synthetic_u1_workspace(tmp_path)
    out_root = tmp_path / "outputs"
    run_roots = u1_cli.main(
        [
            "snapshots",
            "--u1-config",
            (REPO_ROOT / DEFAULT_U1_CONFIG_PATH).as_posix(),
            "--dataset",
            "cstnet_tls_1.3_tls_core_v2",
            "--data-root",
            data_root.as_posix(),
            "--view-dir",
            view_dir.as_posix(),
            "--ready-cache-root",
            cache_root.as_posix(),
            "--output-root",
            out_root.as_posix(),
        ]
    )
    run_dir = run_roots[0]
    resolved = resolve_u1_settings(
        u1_config_path=REPO_ROOT / DEFAULT_U1_CONFIG_PATH,
        dataset_name="cstnet_tls_1.3_tls_core_v2",
        data_root_override=data_root,
        view_dir_override=view_dir,
        ready_cache_root_override=cache_root,
        output_root_override=out_root,
        extra_overrides={"num_workers": 0, "persistent_workers": False},
    )
    cfg = e2e.build_cfg(resolved["settings"])

    # Build PTG-D spec in run_dir/phase2_ptgd_spec
    ngi_csv = run_dir / "phase1_ngi" / "synthetic_ngi.csv"
    pd.DataFrame(
        [
            {"expert_name": "ip", "feature_name": "ip.len", "importance_score": 0.9},
            {"expert_name": "tcp_core", "feature_name": "tcp.len", "importance_score": 0.8},
            {"expert_name": "tcp_options", "feature_name": "tcp.options.mss_val", "importance_score": 0.7},
            {"expert_name": "tls_record", "feature_name": "tls.record.content_type", "importance_score": 0.95},
            {"expert_name": "tls_handshake", "feature_name": "tls.handshake.type", "importance_score": 0.85},
        ]
    ).to_csv(ngi_csv, index=False)
    ptgd_spec_path, _ = e2e.build_ptgd_from_ngi(cfg, ngi_csv, run_dir / "phase2_ptgd_spec")

    full_ds, _, _, _, num_classes = e2e.build_distilled_dataloaders(cfg, None, eval_only=True)
    ptgd_ds, _, _, _, _ = e2e.build_distilled_dataloaders(cfg, str(ptgd_spec_path), eval_only=True)

    # Save PTT-Full (d=128), PTT-Distilled (d=32), PTT-Lite (d=20) checkpoints
    for ckpt_rel, ds_obj, dim, extra_meta in (
        ("phase0_sparse_full/best_stage_b_val_f1.pth", full_ds, 128, {}),
        ("phase3_sparse_distilled/best_stage_b_val_f1.pth", ptgd_ds, 32, {}),
        (
            "phase4_sparse_lite_joint_kd/lite_joint_kd_d20_emb0p0_deploy.pth",
            ptgd_ds,
            20,
            {"stage": "deploy", "d_lite": 20, "num_classes": num_classes},
        ),
    ):
        model = SparseHierarchicalMoE(
            config_path=cfg.config_path,
            vocab_path=cfg.vocab_path_override,
            num_classes=num_classes,
            expert_graph_info=ds_obj.expert_graphs,
            use_flow_features=False,
            num_flow_features=0,
            hidden_dim=dim,
            num_heads=4,
            dropout_rate=0.1,
            sparse_mask_mode="presence_mask",
            sparse_dispatch_mode="grouped",
            always_keep_experts=["ip", "tcp_core"],
        )
        ckpt_file = run_dir / ckpt_rel
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), **extra_meta}, ckpt_file)

    # 1) Standalone 3-model evaluation
    ptt_eval.main(["--run-dir", run_dir.as_posix(), "--models", "full", "distilled", "lite"])
    eval_df = pd.read_csv(run_dir / "ptt_family_eval" / "ptt_family_eval_summary.csv")
    assert list(eval_df["model"]) == ["PTT-Full", "PTT-Distilled", "PTT-Lite"]
    assert list(eval_df["hidden_dim"]) == [128, 32, 20]
    assert (eval_df["effective_sparse_flops_per_batch"] > 0).all()

    # 2) Standalone 3-model CPU benchmark
    cpu_bench.main(
        [
            "--run-dir",
            run_dir.as_posix(),
            "--models",
            "full",
            "distilled",
            "lite",
            "--cpu-threads",
            "1",
            "--warmup-steps",
            "1",
            "--bench-steps",
            "2",
        ]
    )
    bench_df = pd.read_csv(run_dir / "cpu_sparse_moe_benchmark" / "cpu_sparse_e2e_summary.csv")
    assert list(bench_df["model"]) == ["PTT-Full", "PTT-Distilled", "PTT-Lite"]
    assert list(bench_df["hidden_dim"]) == [128, 32, 20]
    assert (bench_df["latency_p50_ms"] > 0).all()
    assert (bench_df["throughput_flows_per_sec"] > 0).all()


def test_phase3_projection_skips_unanchored_stage_a_washout_and_supports_kd(tmp_path: Path) -> None:
    data_root, view_dir, cache_root, _ = _create_synthetic_u1_workspace(tmp_path)
    out_root = tmp_path / "outputs"

    # 1) Verify snapshot separation: Phase 0 runs 100 Stage-A epochs, Phase 3 runs 0 Stage-A epochs
    snap_roots = u1_cli.main(
        [
            "snapshots",
            "--u1-config",
            (REPO_ROOT / DEFAULT_U1_CONFIG_PATH).as_posix(),
            "--dataset",
            "cstnet_tls_1.3_tls_core_v2",
            "--data-root",
            data_root.as_posix(),
            "--view-dir",
            view_dir.as_posix(),
            "--ready-cache-root",
            cache_root.as_posix(),
            "--output-root",
            out_root.as_posix(),
        ]
    )
    snap_dir = snap_roots[0] / "config_snapshots"
    p0_snap = json.loads((snap_dir / "phase0_full_config.json").read_text(encoding="utf-8"))
    p3_snap = json.loads((snap_dir / "phase3_distilled_config.json").read_text(encoding="utf-8"))
    assert p0_snap["run_config"]["stage_a_epochs"] == 100
    assert p0_snap["run_config"]["eval_every_n_epochs"] == 1
    assert p3_snap["phase3_stage_a_epochs"] == 0
    assert p3_snap["run_config"]["stage_a_epochs"] == 0

    # Random-init ablation fallback still runs full Stage A when phase3_stage_a_epochs is None
    random_cfg = e2e.build_cfg(
        {
            "stage_a_epochs": 77,
            "phase3_student_init_mode": "random",
            "enable_embedding_distill_phase3": False,
            "phase3_stage_a_epochs": None,
        }
    )
    assert e2e.resolve_phase3_stage_a_epochs(random_cfg) == 77

    # 2) Run mini E2E with phase3_stage_a_epochs=0 and phase3_kd_alpha=0.10
    resolved = resolve_u1_settings(
        u1_config_path=REPO_ROOT / DEFAULT_U1_CONFIG_PATH,
        dataset_name="cstnet_tls_1.3_tls_core_v2",
        data_root_override=data_root,
        view_dir_override=view_dir,
        ready_cache_root_override=cache_root,
        output_root_override=out_root,
        extra_overrides={
            "num_workers": 0,
            "persistent_workers": False,
            "stage_a_epochs": 1,
            "stage_b_epochs": 1,
            "phase3_stage_a_epochs": 0,
            "phase3_kd_alpha": 0.10,
            "lite_joint_l1_epochs": 1,
            "lite_joint_l2_epochs": 1,
            "topk_per_expert": 1,
            "stage_a_training_precision": "fp32",
        },
    )
    import sparse_e2e_full_pipeline as sparse_e2e

    e2e_dir = sparse_e2e.run_sparse_e2e_pipeline(
        dict(resolved["settings"]),
        resolved_bundle=resolved,
    )
    p0_sel = json.loads(
        (e2e_dir / "phase0_sparse_full" / "phase0_sparse_full" / "stage_a_selection.json").read_text(
            encoding="utf-8"
        )
    )
    p3_sel = json.loads(
        (
            e2e_dir
            / "phase3_sparse_distilled"
            / "phase3_sparse_distilled"
            / "stage_a_selection.json"
        ).read_text(encoding="utf-8")
    )
    assert p0_sel["selected_epoch"] == 1
    assert p3_sel["selected_epoch"] == 0
    assert p3_sel["stage_b_reload_verified"] is True
    comp_df = pd.read_csv(e2e_dir / "comparison_summary.csv")
    assert len(comp_df) == 3
    assert comp_df["f1_macro"].notna().all()
