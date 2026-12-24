import pandas as pd

from utils.dataframe_tools import (
    _balanced_flow_partition,
    _flow_count_stratified_partition,
    global_stratified_split_memory_optimized,
)


def test_balanced_flow_partition_targets_packet_load_not_only_flow_count() -> None:
    train, validation, test = _balanced_flow_partition(
        {f"flow-{index}": 10 for index in range(10)},
        validation_size=0.1,
        test_size=0.1,
    )
    assert (len(train), len(validation), len(test)) == (8, 1, 1)


def test_balanced_flow_partition_is_deterministic_and_keeps_nonempty_splits() -> None:
    counts = {"large": 900, "small-a": 50, "small-b": 50}
    first = _balanced_flow_partition(counts, validation_size=0.1, test_size=0.1)
    second = _balanced_flow_partition(counts, validation_size=0.1, test_size=0.1)
    assert first == second
    assert first == (["large"], ["small-a"], ["small-b"])


def test_flow_count_partition_targets_flow_count_even_for_skewed_packet_load() -> None:
    counts = {"huge": 1_000_000, **{f"small-{index}": 10 for index in range(24)}}
    train, validation, test = _flow_count_stratified_partition(
        counts,
        validation_size=0.1,
        test_size=0.1,
        flow_length_bins=4,
        random_state=42,
    )
    assert (len(train), len(validation), len(test)) == (20, 2, 3)
    assert set(train).isdisjoint(validation)
    assert set(train).isdisjoint(test)
    assert set(validation).isdisjoint(test)
    assert set(train) | set(validation) | set(test) == set(counts)


def test_flow_count_partition_is_deterministic_and_length_stratified() -> None:
    counts = {f"flow-{index}": index + 1 for index in range(100)}
    first = _flow_count_stratified_partition(
        counts,
        validation_size=0.1,
        test_size=0.1,
        flow_length_bins=4,
        random_state=7,
    )
    second = _flow_count_stratified_partition(
        counts,
        validation_size=0.1,
        test_size=0.1,
        flow_length_bins=4,
        random_state=7,
    )
    assert first == second
    assert tuple(map(len, first)) == (80, 10, 10)
    for partition in first:
        lengths = [counts[flow_id] for flow_id in partition]
        assert min(lengths) <= 25
        assert max(lengths) >= 76


def test_global_flow_count_split_preserves_flows_and_targets_counts(tmp_path) -> None:
    source = tmp_path / "source.csv"
    split_dir = tmp_path / "split"
    rows = []
    for label in ("a", "b"):
        for flow_index in range(25):
            for packet_index in range(flow_index + 1):
                rows.append(
                    {
                        "label": label,
                        "stream_id": f"{label}-{flow_index}",
                        "frame_num": packet_index,
                    }
                )
    pd.DataFrame(rows).to_csv(source, index=False)

    global_stratified_split_memory_optimized(
        str(source),
        str(split_dir),
        split_by_flow=True,
        stratify_by_flow_length=True,
        flow_balance_mode="count",
        flow_length_bins=4,
        show_progress=False,
    )

    flow_sets = {}
    for split, filename in {
        "train": "train_set.csv",
        "validation": "validation_set.csv",
        "test": "test_set.csv",
    }.items():
        frame = pd.read_csv(split_dir / filename)
        flow_sets[split] = set(frame["stream_id"])
        assert frame.groupby("stream_id")["label"].nunique().max() == 1
    assert tuple(len(flow_sets[name]) for name in ("train", "validation", "test")) == (40, 4, 6)
    assert flow_sets["train"].isdisjoint(flow_sets["validation"])
    assert flow_sets["train"].isdisjoint(flow_sets["test"])
    assert flow_sets["validation"].isdisjoint(flow_sets["test"])
