from typing import Any, Dict

from torch_geometric.loader import DataLoader
import torch


def effective_flops_from_execution_counts(
    flops_report: Dict[str, Any],
    execution_counts: Dict[str, int],
    packet_count: int | None = None,
) -> float:
    if packet_count is None:
        total = float(flops_report["always_on_flops_per_batch"])
    else:
        if isinstance(packet_count, bool) or int(packet_count) != packet_count or int(packet_count) <= 0:
            raise ValueError("packet_count must be a positive integer")
        total = float(flops_report["always_on_flops_per_sample"]) * int(packet_count)
    costs = flops_report["expert_flops_per_sample"]
    missing = set(costs) - set(execution_counts)
    if missing:
        raise KeyError(f"Missing execution counts for experts: {sorted(missing)}")
    return total + sum(
        float(execution_counts[name]) * float(cost) for name, cost in costs.items()
    )


def estimate_sparse_moe_flops(
    expert_graphs: Dict[str, Dict],
    hidden_dim: int,
    num_heads: int,
    num_classes: int,
    packets_per_batch: int,
    num_total_experts: int,
) -> Dict[str, Any]:
    f = int(hidden_dim)
    h = int(num_heads)
    c = int(num_classes)
    b = int(packets_per_batch)
    if b <= 0:
        raise ValueError("packets_per_batch must be positive")
    t = int(num_total_experts)
    train_multiplier = 3.0

    expert_flops_per_sample = {}
    detail = {}
    total_nodes = 0
    total_edges = 0
    for name, graph in expert_graphs.items():
        n = int(len(graph["all_nodes"]))
        e = int(graph["edge_index"].shape[1])

        proj1 = n * f * (h * f)
        attn1 = e * h * (2 * f)
        agg1 = e * h * f
        proj2 = n * (h * f) * f
        attn2 = e * (2 * f)
        agg2 = e * f
        expert_forward = int(proj1 + attn1 + agg1 + proj2 + attn2 + agg2)

        expert_flops_per_sample[name] = expert_forward
        detail[name] = {
            "nodes": n,
            "edges": e,
            "forward_flops_per_packet": expert_forward,
        }
        total_nodes += n
        total_edges += e

    gate_per_sample = (f * t) * (f // 2) + (f // 2) * t
    weighted_sum_per_sample = 2 * t * f
    aggregator_per_sample = f * (2 * f) + (2 * f) * c
    always_on_flops_per_sample = int(
        gate_per_sample + weighted_sum_per_sample + aggregator_per_sample
    )
    always_on_flops_per_batch = int(b * always_on_flops_per_sample)
    dense_flops_per_batch = int(
        always_on_flops_per_batch + b * sum(expert_flops_per_sample.values())
    )

    return {
        "hidden_dim": f,
        "num_heads": h,
        "num_classes": c,
        "packets_per_batch_assumed": b,
        "num_total_experts": t,
        "train_multiplier_assumed": train_multiplier,
        "total_nodes": int(total_nodes),
        "total_edges": int(total_edges),
        "experts": detail,
        "expert_flops_per_sample": expert_flops_per_sample,
        "always_on_flops_per_sample": always_on_flops_per_sample,
        "always_on_flops_per_batch": always_on_flops_per_batch,
        "dense_flops_per_batch": dense_flops_per_batch,
        "dense_train_flops_per_batch": int(dense_flops_per_batch * train_multiplier),
    }

def diagnose_gate_weights_for_class(model, dataset, target_class_name, label_to_int, device):
    """
    为一个特定的目标类别，诊断其相关特征的门控权重。
    """
    print("\n" + "-"*30)
    print(f"Diagnosing for class: '{target_class_name}'")
    print("-"*30)

    # 1. 从数据集中找到一个属于该类别的样本
    target_label_id = label_to_int.get(target_class_name)
    if target_label_id is None:
        print(f" -> 错误: 类别 '{target_class_name}' 不在标签映射中。")
        return

    target_graph = None
    # 创建一个临时的DataLoader来高效地查找样本
    diag_loader = DataLoader(dataset, batch_size=1, shuffle=False)
    for g in diag_loader:
        if g.y.item() == target_label_id:
            target_graph = g
            break
    
    if target_graph is None:
        print(f" -> 警告: 在数据集中找不到任何 '{target_class_name}' 的样本，跳过诊断。")
        return

    # 2. 识别出这个样本实际拥有的特征（节点）
    #    data.keys 是PyG中获取一个Data对象所有属性的正确方法
    # present_fields_in_sample = [f for f in model.node_fields if f in target_graph.keys]
    present_fields_in_sample = [f for f in model.node_fields if f in target_graph.keys()]
    
    if not present_fields_in_sample:
        print(" -> 警告: 这个样本不包含任何模型已知的特征。")
        return
        
    print(f" -> 样本实际用到的节点字段: {present_fields_in_sample}")
    print(" -> 正在检查这些字段的门控权重...")

    # 3. 检查这些字段对应的门控权重
    with torch.no_grad():
        g = torch.sigmoid(model.feature_mask_logits).cpu()
        for field_name in present_fields_in_sample:
            try:
                # 从模型的总节点列表中找到该特征的索引
                idx = model.node_fields.index(field_name)
                gate_value = g[idx].item()
                
                # 为了突出显示，我们格式化输出
                status = "OPEN" if gate_value > 0.5 else "CLOSED"
                if gate_value < 0.1: status = "!!! ALMOST KILLED !!!"

                print(f'   - {field_name:35s} gate = {gate_value:.4f}  ({status})')
            except ValueError:
                # 理论上不应发生，因为present_fields_in_sample已经是model.node_fields的子集
                pass

# ==================================================================================
