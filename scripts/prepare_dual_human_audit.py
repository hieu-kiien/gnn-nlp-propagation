"""Prepare strictly blind dual-annotator workspaces and merge IAA results.

Protects ``data/interim/`` original single-gold CSVs while creating isolated
``annotator_1`` and ``annotator_2`` blind workspaces (with ``gold_adjudicated_*``,
``gold_notes``, and ``annotator_*`` columns blanked), and provides fail-fast
``sample_id`` merging that leaves disagreements blank for manual adjudication.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

AUDIT_CSV_FILES: tuple[str, ...] = (
    "pilot_calibration_vi_20.csv",
    "human_audit_vi_120.csv",
    "human_audit_vn_30_trees.csv",
)

MACHINE_KEY_FILES: tuple[str, ...] = (
    "pilot_calibration_vi_20_machine_key.csv",
    "human_audit_vi_120_machine_key.csv",
    "human_audit_vn_30_trees_machine_key.csv",
)

PAIR_LABEL_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("stance", "annotator_1_stance", "annotator_2_stance"),
    ("hostility", "annotator_1_hostility", "annotator_2_hostility"),
)

TREE_LABEL_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("polar_grade", "annotator_1_polar_grade", "annotator_2_polar_grade"),
)


def _is_audit_blank_column(col: str) -> bool:
    return (
        col.startswith("annotator_1_")
        or col.startswith("annotator_2_")
        or col.startswith("gold_adjudicated_")
        or col == "gold_notes"
    )


def _read_csv_checked(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing audit CSV: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        if "sample_id" not in fieldnames:
            raise ValueError(f"CSV '{path}' is missing required 'sample_id' column.")
        rows: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        for row in reader:
            sid = str(row.get("sample_id") or "").strip()
            if not sid:
                raise ValueError(f"CSV '{path}' contains a row with empty 'sample_id'.")
            if sid in seen_ids:
                raise ValueError(f"CSV '{path}' contains duplicate sample_id {sid!r}.")
            seen_ids.add(sid)
            rows.append({k: ("" if v is None else str(v)) for k, v in row.items()})
    return fieldnames, rows


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})


def _write_instructions(out_path: Path, a1_dir: Path, a2_dir: Path, out_dir: Path) -> None:
    text = f"""# Hướng Dẫn Chấm Mù 2 Người (Dual-Annotator Blind IAA)

## 1. Quy tắc bắt buộc (Chống lộ nhãn & hỏng CSV)
- **KHÔNG** mở hoặc lưu các tệp `.csv` bằng Microsoft Excel (dễ hỏng UTF-8/emoji và khóa file gây `WinError 5`).
- **KHÔNG** đặt `audit_a1/` hoặc `audit_a2/` trong OneDrive / Google Drive khi đang chạy UI.
- Luôn chạy với cờ `--lock-role` tách riêng từng thư mục và cổng:

```powershell
# Người chấm 1 (Kiên):
python -m scripts.human_audit_ui --data-dir "{a1_dir}" --lock-role annotator_1 --port 8766

# Người chấm 2 (Thuyên):
python -m scripts.human_audit_ui --data-dir "{a2_dir}" --lock-role annotator_2 --port 8767
```

## 2. 3 Luật thống nhất trên tiếng lóng VOZ (Chấm thử `pilot_001`–`pilot_010` trước)
1. **Thread hỏi xin lời khuyên (`Có nên X?`):**
   - Khuyên làm theo OP -> `support`
   - Khuyên ngược lại / bác tiền đề -> `oppose`
   - Hỏi thêm thông tin / kể chuyện trung lập -> `neutral`
2. **Chửi thề cảm thán & công kích bên thứ 3 (`vl`, `sĩ làm đ gì`):**
   - Chửi thề cảm thán không công kích người -> `clean`
   - Chửi bên thứ 3 để bênh parent -> `support` + `uncivil`
   - Chửi thẳng parent -> `oppose` + `uncivil`
3. **Mỉa mai `:)))`:**
   - Mỉa mai bác bỏ ý parent -> `oppose` + `clean`
   - Đùa hưởng ứng cùng phe -> `support` + `clean`

## 3. Gộp kết quả & Hòa giải sau khi 2 người chấm xong
```powershell
python -m scripts.prepare_dual_human_audit --merge --a1-dir "{a1_dir}" --a2-dir "{a2_dir}" --out-dir "{out_dir}"
```
- Mọi cặp hoặc cây có bất đồng (`|v1 - v2| >= 1` trên 30 cây, hoặc lệch stance/hostility) sẽ bị **để trống `gold_adjudicated_*`** và liệt kê rõ `sample_id` để 2 người hòa giải trước khi chạy `compute_kappa.py --strict-adjudication`.
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")


def prepare_blind_workspaces(
    *,
    src_dir: Path,
    backup_dir: Path,
    a1_dir: Path,
    a2_dir: Path,
    out_dir: Path,
    instructions_path: Path | None = None,
    force_backup: bool = False,
) -> dict[str, Any]:
    """Back up original CSVs and write clean blind workspaces for A1 and A2."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    a1_dir.mkdir(parents=True, exist_ok=True)
    a2_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "src_dir": str(src_dir),
        "backup_dir": str(backup_dir),
        "a1_dir": str(a1_dir),
        "a2_dir": str(a2_dir),
        "files": {},
    }

    for fname in AUDIT_CSV_FILES:
        src_file = src_dir / fname
        fieldnames, rows = _read_csv_checked(src_file)
        bak_file = backup_dir / fname
        if force_backup or not bak_file.exists():
            shutil.copy2(src_file, bak_file)

        blind_rows: list[dict[str, str]] = []
        for row in rows:
            clean = dict(row)
            for col in fieldnames:
                if _is_audit_blank_column(col):
                    clean[col] = ""
            blind_rows.append(clean)

        _write_csv(a1_dir / fname, fieldnames, blind_rows)
        _write_csv(a2_dir / fname, fieldnames, blind_rows)
        summary["files"][fname] = {
            "rows": len(blind_rows),
            "blanked_columns": [c for c in fieldnames if _is_audit_blank_column(c)],
        }

    for mk in MACHINE_KEY_FILES:
        mk_src = src_dir / mk
        if mk_src.is_file():
            mk_bak = backup_dir / mk
            if force_backup or not mk_bak.exists():
                shutil.copy2(mk_src, mk_bak)
        for target_dir in (a1_dir, a2_dir):
            leaked = target_dir / mk
            if leaked.exists():
                leaked.unlink()

    if instructions_path is not None:
        _write_instructions(instructions_path, a1_dir, a2_dir, out_dir)
        summary["instructions_path"] = str(instructions_path)

    return summary


def merge_blind_workspaces(
    *,
    src_dir: Path,
    a1_dir: Path,
    a2_dir: Path,
    out_dir: Path,
    summary_json: Path | None = None,
    reset_gold: bool = False,
    require_complete: bool = False,
) -> dict[str, Any]:
    """Merge annotator_1 and annotator_2 CSVs strictly by ``sample_id``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "a1_dir": str(a1_dir),
        "a2_dir": str(a2_dir),
        "out_dir": str(out_dir),
        "files": {},
        "total_incomplete_rows": 0,
        "total_unresolved_disagreements": 0,
    }

    for fname in AUDIT_CSV_FILES:
        fieldnames, a1_rows = _read_csv_checked(a1_dir / fname)
        _, a2_rows = _read_csv_checked(a2_dir / fname)
        base_path = src_dir / fname
        _, base_rows = _read_csv_checked(base_path) if base_path.is_file() else (fieldnames, a1_rows)

        a1_by_id = {r["sample_id"]: r for r in a1_rows}
        a2_by_id = {r["sample_id"]: r for r in a2_rows}
        base_by_id = {r["sample_id"]: r for r in base_rows}

        if set(a1_by_id.keys()) != set(a2_by_id.keys()):
            missing_in_a2 = sorted(set(a1_by_id) - set(a2_by_id))
            missing_in_a1 = sorted(set(a2_by_id) - set(a1_by_id))
            raise ValueError(
                f"sample_id mismatch in '{fname}': missing_in_a2={missing_in_a2[:5]}, missing_in_a1={missing_in_a1[:5]}"
            )
        if set(base_by_id.keys()) != set(a1_by_id.keys()):
            raise ValueError(f"sample_id mismatch between '{base_path}' and '{a1_dir / fname}'.")

        existing_gold_by_id: dict[str, dict[str, str]] = {}
        out_path = out_dir / fname
        if out_path.is_file() and not reset_gold:
            _, ex_rows = _read_csv_checked(out_path)
            existing_gold_by_id = {r["sample_id"]: r for r in ex_rows}

        is_tree = fname == "human_audit_vn_30_trees.csv"
        field_specs = TREE_LABEL_FIELDS if is_tree else PAIR_LABEL_FIELDS

        merged_rows: list[dict[str, str]] = []
        missing_samples: list[dict[str, Any]] = []
        disagreement_samples: list[dict[str, Any]] = []
        unresolved_disagreements = 0
        unanimous_count = 0

        for base_row in base_rows:
            sid = base_row["sample_id"]
            r1 = a1_by_id[sid]
            r2 = a2_by_id[sid]
            ex = existing_gold_by_id.get(sid, {})
            out_row = dict(base_row)

            # Reset all audit/gold fields before populating cleanly from A1/A2.
            for col in fieldnames:
                if _is_audit_blank_column(col):
                    out_row[col] = ""

            for col in fieldnames:
                if col.startswith("annotator_1_"):
                    out_row[col] = r1.get(col, "")
                elif col.startswith("annotator_2_"):
                    out_row[col] = r2.get(col, "")

            row_missing_tasks: list[str] = []
            row_disagreements: dict[str, dict[str, str]] = {}
            for task_name, c1, c2 in field_specs:
                gold_col = f"gold_adjudicated_{task_name}"
                v1 = str(out_row.get(c1) or "").strip()
                v2 = str(out_row.get(c2) or "").strip()
                if not v1 or not v2:
                    row_missing_tasks.append(task_name)
                    out_row[gold_col] = ""
                elif v1.lower() == v2.lower():
                    out_row[gold_col] = v1.lower() if not is_tree else v1
                else:
                    existing_gold = str(ex.get(gold_col) or "").strip()
                    out_row[gold_col] = existing_gold
                    row_disagreements[task_name] = {
                        "annotator_1": v1,
                        "annotator_2": v2,
                        "gold_adjudicated": existing_gold,
                    }
                    if not existing_gold:
                        unresolved_disagreements += 1

            if ex.get("gold_notes") and not reset_gold:
                out_row["gold_notes"] = ex["gold_notes"]

            if row_missing_tasks:
                missing_samples.append({"sample_id": sid, "missing": row_missing_tasks})
            if row_disagreements:
                disagreement_samples.append({"sample_id": sid, "tasks": row_disagreements})
            elif not row_missing_tasks:
                unanimous_count += 1

            merged_rows.append(out_row)

        _write_csv(out_path, fieldnames, merged_rows)
        report["files"][fname] = {
            "total_rows": len(merged_rows),
            "unanimous_complete": unanimous_count,
            "missing_rows": len(missing_samples),
            "disagreement_rows": len(disagreement_samples),
            "unresolved_disagreements": unresolved_disagreements,
            "missing_samples": missing_samples,
            "disagreement_samples": disagreement_samples,
        }
        report["total_incomplete_rows"] += len(missing_samples)
        report["total_unresolved_disagreements"] += unresolved_disagreements

    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if require_complete and (
        report["total_incomplete_rows"] > 0 or report["total_unresolved_disagreements"] > 0
    ):
        raise SystemExit(2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and merge blind dual-human IAA CSVs.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="Create backup + clean blind A1/A2 directories.")
    mode.add_argument("--merge", action="store_true", help="Merge A1/A2 CSVs strictly by sample_id.")
    parser.add_argument("--src-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--backup-dir", type=Path, default=Path("scratch/human_audit_v1_single_gold_backup"))
    parser.add_argument("--a1-dir", type=Path, default=Path("scratch/audit_a1"))
    parser.add_argument("--a2-dir", type=Path, default=Path("scratch/audit_a2"))
    parser.add_argument("--out-dir", type=Path, default=Path("scratch/audit_merged"))
    parser.add_argument("--summary-json", type=Path, default=Path("scratch/dual_audit_merge_summary.json"))
    parser.add_argument("--force-backup", action="store_true")
    parser.add_argument("--reset-gold", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    if args.prepare:
        instr_path = args.a1_dir.parent / "README_DUAL_AUDIT_INSTRUCTIONS.md"
        res = prepare_blind_workspaces(
            src_dir=args.src_dir,
            backup_dir=args.backup_dir,
            a1_dir=args.a1_dir,
            a2_dir=args.a2_dir,
            out_dir=args.out_dir,
            instructions_path=instr_path,
            force_backup=bool(args.force_backup),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    try:
        res = merge_blind_workspaces(
            src_dir=args.src_dir,
            a1_dir=args.a1_dir,
            a2_dir=args.a2_dir,
            out_dir=args.out_dir,
            summary_json=args.summary_json,
            reset_gold=bool(args.reset_gold),
            require_complete=bool(args.require_complete),
        )
        for fname, info in res["files"].items():
            need_adj = [d["sample_id"] for d in info["disagreement_samples"]]
            print(
                f"{fname}: total={info['total_rows']}, unanimous={info['unanimous_complete']}, "
                f"missing={info['missing_rows']}, disagreements={info['disagreement_rows']}, "
                f"unresolved={info['unresolved_disagreements']}, need_adjudication={need_adj}"
            )
    except SystemExit as exc:
        print(
            f"[ERROR] Dual-audit merge incomplete or has unresolved disagreements (exit={exc.code}).",
            file=sys.stderr,
        )
        raise


if __name__ == "__main__":
    main()
