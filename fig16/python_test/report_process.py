import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TARGET_OPS = {
    "xa": "XAttention",
    "pa": "PagedAttentionMaskNdKernel",
}
METRIC_CONFIGS = {
    "duration_us": {
        "primary_candidates": ["Task Duration(us)", "task_time(us)"],
        "fallback_candidates": [],
    },
    "effective_tflops": {
        "primary_candidates": [
            "Effective TFLOPS",
            "Effective TFLOPS(TFLOPS)",
            "Effective TFLOPS(TFLOP/s)",
            "Effective TFLOPS [TFLOPS]",
        ],
        "fallback_candidates": ["cube_utilization(%)"],
    },
    "memory_pipeline_busy_pct": {
        "primary_candidates": [
            "Memory Pipeline Busy (%)",
            "Memory Pipeline Busy(%)",
            "Memory Pipeline Busy %",
        ],
        "fallback_candidates": [
            "aic_mte2_ratio",
            "aiv_mte2_ratio",
            "aic_mte1_ratio",
            "aiv_mte3_ratio",
        ],
    },
}
RELATED_COLUMNS_HINT = {
    "effective_tflops": ["cube_utilization(%)"],
    "memory_pipeline_busy_pct": [
        "aic_mte1_ratio",
        "aic_mte2_ratio",
        "aiv_mte2_ratio",
        "aiv_mte3_ratio",
    ],
}
OUTPUT_COLUMNS = [
    "xa_duration_us",
    "pa_duration_us",
    "xa_effective_tflops",
    "pa_effective_tflops",
    "xa_memory_pipeline_busy_pct",
    "pa_memory_pipeline_busy_pct",
]


def find_latest_op_summary_csv() -> Path:
    csv_paths = list(BASE_DIR.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    if not csv_paths:
        raise FileNotFoundError(
            f"No op_summary csv found under {BASE_DIR}."
        )
    return max(csv_paths, key=lambda path: path.stat().st_mtime)


def normalize_column_name(column_name: str) -> str:
    return "".join(ch.lower() for ch in column_name if ch.isalnum())


def find_matching_column(columns: list[str], candidates: list[str]) -> str | None:
    normalized_to_column = {
        normalize_column_name(column_name): column_name for column_name in columns
    }
    for candidate in candidates:
        matched_column = normalized_to_column.get(normalize_column_name(candidate))
        if matched_column is not None:
            return matched_column

    for column_name in columns:
        normalized_column = normalize_column_name(column_name)
        for candidate in candidates:
            normalized_candidate = normalize_column_name(candidate)
            if normalized_candidate in normalized_column:
                return column_name
    return None


def resolve_metric_columns(
    columns: list[str],
) -> dict[str, dict[str, str | None]]:
    metric_columns = {}
    for metric_name, metric_config in METRIC_CONFIGS.items():
        primary_column = find_matching_column(
            columns, metric_config["primary_candidates"]
        )
        if primary_column is not None:
            metric_columns[metric_name] = {
                "column": primary_column,
                "source": "primary",
            }
            continue

        fallback_column = find_matching_column(
            columns, metric_config["fallback_candidates"]
        )
        metric_columns[metric_name] = {
            "column": fallback_column,
            "source": "fallback" if fallback_column is not None else None,
        }
    return metric_columns


def format_metric_value(raw_value: str, source_column: str | None) -> str:
    if source_column is None:
        return ""
    if source_column.endswith("_ratio"):
        return f"{float(raw_value) * 100:.3f}"
    return raw_value


def read_csv_columns(csv_path: Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.reader(csv_file)
        return next(reader)


def read_target_rows(
    csv_path: Path,
    selected_columns: list[str],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    xa_rows = []
    pa_rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            op_type = row["OP Type"]
            if op_type == TARGET_OPS["xa"]:
                xa_rows.append({column: row[column] for column in selected_columns})
            elif op_type == TARGET_OPS["pa"]:
                pa_rows.append({column: row[column] for column in selected_columns})
    return xa_rows, pa_rows


def build_output_rows(
    xa_rows: list[dict[str, str]],
    pa_rows: list[dict[str, str]],
    metric_columns: dict[str, dict[str, str | None]],
) -> list[dict[str, str]]:
    pair_count = min(len(xa_rows), len(pa_rows))
    if pair_count == 0:
        raise ValueError("No paired XAttention and PagedAttentionMaskNdKernel records found.")
    if len(xa_rows) != len(pa_rows):
        print(
            "Warning: XA and PA record counts are not equal, only the aligned prefix will be exported. "
            f"xa={len(xa_rows)}, pa={len(pa_rows)}"
        )

    output_rows = []
    for idx in range(pair_count):
        xa_row = xa_rows[idx]
        pa_row = pa_rows[idx]
        duration_column = metric_columns["duration_us"]["column"]
        effective_tflops_column = metric_columns["effective_tflops"]["column"]
        memory_pipeline_busy_column = metric_columns["memory_pipeline_busy_pct"]["column"]
        output_rows.append(
            {
                "xa_duration_us": xa_row[duration_column],
                "pa_duration_us": pa_row[duration_column],
                "xa_effective_tflops": format_metric_value(
                    xa_row[effective_tflops_column] if effective_tflops_column is not None else "",
                    effective_tflops_column,
                ),
                "pa_effective_tflops": format_metric_value(
                    pa_row[effective_tflops_column] if effective_tflops_column is not None else "",
                    effective_tflops_column,
                ),
                "xa_memory_pipeline_busy_pct": format_metric_value(
                    xa_row[memory_pipeline_busy_column] if memory_pipeline_busy_column is not None else "",
                    memory_pipeline_busy_column,
                ),
                "pa_memory_pipeline_busy_pct": format_metric_value(
                    pa_row[memory_pipeline_busy_column] if memory_pipeline_busy_column is not None else "",
                    memory_pipeline_busy_column,
                ),
            }
        )

    return output_rows


def main() -> None:
    csv_path = find_latest_op_summary_csv()
    all_columns = read_csv_columns(csv_path)
    metric_columns = resolve_metric_columns(all_columns)

    selected_columns = ["OP Type"]
    for metric_info in metric_columns.values():
        column_name = metric_info["column"]
        if column_name is not None and column_name not in selected_columns:
            selected_columns.append(column_name)

    xa_rows, pa_rows = read_target_rows(csv_path, selected_columns)

    for metric_name, metric_info in metric_columns.items():
        column_name = metric_info["column"]
        column_source = metric_info["source"]
        if column_name is not None:
            source_desc = "exact metric column" if column_source == "primary" else "fallback column"
            print(f"{metric_name}: using {source_desc} '{column_name}'")
            continue
        related_columns = [
            hint for hint in RELATED_COLUMNS_HINT.get(metric_name, []) if hint in all_columns
        ]
        related_columns_text = ", ".join(related_columns) if related_columns else "none"
        print(
            f"{metric_name}: not found in '{csv_path.name}'. "
            f"Related available columns: {related_columns_text}"
        )

    output_rows = build_output_rows(xa_rows, pa_rows, metric_columns)
    with (BASE_DIR / "perf.csv").open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)


if __name__ == "__main__":
    main()
