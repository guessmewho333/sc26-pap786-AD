#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

HEADERS = ["", "beam_size", "Mean E2E Latency", "Median E2E Latency", "P99 E2E Latency"]
DEFAULT_MODEL_ORDER = ["0.6B", "1.7B", "4B"]
DEFAULT_BEAM_ORDER = [128, 256, 512]
DEFAULT_SHEET_NAME = "QwenBeam"
DEFAULT_CREATOR = "xLLM"
DEFAULT_APPLICATION = "xLLM Benchmark Exporter"


def load_results(path: Path) -> Dict[Tuple[str, int], dict]:
    results: Dict[Tuple[str, int], dict] = {}
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            key = (item["model_label"], int(item["beam_size"]))
            results[key] = item
    return results


def sort_model_labels(labels: Iterable[str], preferred_order: Sequence[str]) -> List[str]:
    preferred_rank = {label: index for index, label in enumerate(preferred_order)}
    return sorted(labels, key=lambda label: (preferred_rank.get(label, len(preferred_rank)), label))


def infer_model_order(
    results: Dict[Tuple[str, int], dict], model_order: Optional[Sequence[str]]
) -> List[str]:
    available = {model for model, _ in results}
    if model_order:
        return [model for model in model_order if model in available]
    return sort_model_labels(available, DEFAULT_MODEL_ORDER)


def infer_beam_order(
    results: Dict[Tuple[str, int], dict], beam_order: Optional[Sequence[int]]
) -> List[int]:
    available = {beam for _, beam in results}
    if beam_order:
        return [beam for beam in beam_order if beam in available]
    preferred_rank = {beam: index for index, beam in enumerate(DEFAULT_BEAM_ORDER)}
    return sorted(available, key=lambda beam: (preferred_rank.get(beam, len(preferred_rank)), beam))


def ordered_rows(
    results: Dict[Tuple[str, int], dict],
    model_order: Sequence[str],
    beam_order: Sequence[int],
    strict: bool,
) -> List[List[object]]:
    rows: List[List[object]] = [HEADERS]
    for model in model_order:
        first_row_for_model = True
        for beam in beam_order:
            item = results.get((model, beam))
            if item is None:
                if strict:
                    raise SystemExit(f"missing result for model={model}, beam={beam}")
                continue
            rows.append(
                [
                    model if first_row_for_model else "",
                    beam,
                    round(float(item["mean_e2e_latency_ms"]), 2),
                    round(float(item["median_e2e_latency_ms"]), 2),
                    round(float(item["p99_e2e_latency_ms"]), 2),
                ]
            )
            first_row_for_model = False
    return rows


def write_csv(
    path: Path,
    results: Dict[Tuple[str, int], dict],
    model_order: Sequence[str],
    beam_order: Sequence[int],
    strict: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["model", "beam_size", "Mean E2E Latency", "Median E2E Latency", "P99 E2E Latency"])
        for model in model_order:
            for beam in beam_order:
                item = results.get((model, beam))
                if item is None:
                    if strict:
                        raise SystemExit(f"missing result for model={model}, beam={beam}")
                    continue
                writer.writerow(
                    [
                        model,
                        beam,
                        round(float(item["mean_e2e_latency_ms"]), 2),
                        round(float(item["median_e2e_latency_ms"]), 2),
                        round(float(item["p99_e2e_latency_ms"]), 2),
                    ]
                )


def col_name(index: int) -> str:
    name = ""
    while index:
        index, rem = divmod(index - 1, 26)
        name = chr(65 + rem) + name
    return name


def make_cell(row_idx: int, col_idx: int, value: object, header: bool = False) -> str:
    ref = f"{col_name(col_idx)}{row_idx}"
    style = ' s="1"' if header else ""
    if isinstance(value, (int, float)):
        return f'<c r="{ref}"{style}><v>{value}</v></c>'
    return (
        f'<c r="{ref}" t="inlineStr"{style}>'
        f'<is><t>{escape(str(value))}</t></is></c>'
    )


def sheet_xml(rows: Iterable[List[object]]) -> str:
    row_xml: List[str] = []
    for row_idx, row in enumerate(rows, start=1):
        cells = []
        for col_idx, value in enumerate(row, start=1):
            if value == "" and row_idx != 1:
                continue
            header = row_idx == 1
            cells.append(make_cell(row_idx, col_idx, value, header=header))
        row_xml.append(f'<row r="{row_idx}">{"".join(cells)}</row>')

    merge_ranges: List[str] = []
    start_row = 2
    while start_row <= len(rows):
        label = rows[start_row - 1][0]
        end_row = start_row
        while end_row + 1 <= len(rows) and rows[end_row][0] == "":
            end_row += 1
        if label and end_row > start_row:
            merge_ranges.append(f'<mergeCell ref="A{start_row}:A{end_row}"/>')
        start_row = end_row + 1

    merge_xml = ""
    if merge_ranges:
        merge_xml = f'<mergeCells count="{len(merge_ranges)}">{"".join(merge_ranges)}</mergeCells>'
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetViews><sheetView workbookViewId="0"/></sheetViews>'
        '<sheetFormatPr defaultRowHeight="15"/>'
        '<cols>'
        '<col min="1" max="1" width="12" customWidth="1"/>'
        '<col min="2" max="2" width="12" customWidth="1"/>'
        '<col min="3" max="5" width="22" customWidth="1"/>'
        '</cols>'
        f'<sheetData>{"".join(row_xml)}</sheetData>'
        f'{merge_xml}'
        '</worksheet>'
    )


def write_xlsx(
    path: Path,
    rows: List[List[object]],
    sheet_name: str,
    creator: str,
    application: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>
"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>
"""
    workbook = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="{escape(sheet_name)}" sheetId="1" r:id="rId1"/>
  </sheets>
</workbook>
"""
    workbook_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>
"""
    styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="2">
    <font><sz val="11"/><name val="Calibri"/></font>
    <font><b/><sz val="11"/><name val="Calibri"/></font>
  </fonts>
  <fills count="2">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
  </fills>
  <borders count="1">
    <border><left/><right/><top/><bottom/><diagonal/></border>
  </borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="2">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
    <xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>
  </cellXfs>
  <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>
"""
    core = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:creator>{escape(creator)}</dc:creator>
  <cp:lastModifiedBy>{escape(creator)}</cp:lastModifiedBy>
</cp:coreProperties>
"""
    app = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>{escape(application)}</Application>
</Properties>
"""

    with ZipFile(path, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("docProps/core.xml", core)
        zf.writestr("docProps/app.xml", app)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        zf.writestr("xl/styles.xml", styles)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml(rows))


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Qwen beam benchmark summary to CSV/XLSX.")
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-csv")
    parser.add_argument("--output-xlsx")
    parser.add_argument(
        "--model-order",
        nargs="+",
        default=None,
        help="Optional model order. Unspecified models are skipped.",
    )
    parser.add_argument(
        "--beam-order",
        nargs="+",
        type=int,
        default=None,
        help="Optional beam order. Unspecified beam sizes are skipped.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Skip missing model/beam combinations instead of failing.",
    )
    parser.add_argument("--sheet-name", default=DEFAULT_SHEET_NAME)
    parser.add_argument("--creator", default=DEFAULT_CREATOR)
    parser.add_argument("--application", default=DEFAULT_APPLICATION)
    args = parser.parse_args()

    input_path = Path(args.input_jsonl)
    output_csv = Path(args.output_csv) if args.output_csv else input_path.with_suffix(".csv")
    output_xlsx = Path(args.output_xlsx) if args.output_xlsx else input_path.with_suffix(".xlsx")
    strict = not args.allow_missing

    results = load_results(input_path)
    model_order = infer_model_order(results, args.model_order)
    beam_order = infer_beam_order(results, args.beam_order)
    rows = ordered_rows(results, model_order, beam_order, strict=strict)
    write_csv(output_csv, results, model_order, beam_order, strict=strict)
    write_xlsx(
        output_xlsx,
        rows,
        sheet_name=args.sheet_name,
        creator=args.creator,
        application=args.application,
    )
    print(f"Wrote CSV: {output_csv}")
    print(f"Wrote XLSX: {output_xlsx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
