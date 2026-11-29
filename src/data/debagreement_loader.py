"""Loader for official Scale AI / Oxford DEBAGREEMENT CSV corpus.

Maps integer agreement labels (`0 -> oppose`, `1 -> neutral`, `2 -> support`) and
normalizes parent/reply text, subreddit, hashed author identities, and UTC timestamps
for supervised teacher evaluation or drop-in Two-Tier English training.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data.arctic_shift_vn import hash_author_sha256
from src.utils.text import normalize_nfc

DEBAGREEMENT_LABEL_MAP: dict[str, tuple[str, float]] = {
    "0": ("oppose", -1.0),
    "disagree": ("oppose", -1.0),
    "oppose": ("oppose", -1.0),
    "1": ("neutral", 0.0),
    "neutral": ("neutral", 0.0),
    "2": ("support", 1.0),
    "agree": ("support", 1.0),
    "support": ("support", 1.0),
}


def _parse_utc_epoch(raw: Any) -> float | None:
    if raw is None or str(raw).strip() == "":
        return None
    s = str(raw).strip()
    try:
        return float(s)
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def load_debagreement_csv(
    csv_path: Path | str,
    *,
    max_rows: int | None = None,
    hash_authors: bool = True,
) -> list[dict[str, Any]]:
    """Parse DEBAGREEMENT CSV into canonical stance-labeled comment-reply records."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"DEBAGREEMENT CSV not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            raw_lbl = str(row.get("label") or row.get("agreement") or "").strip().lower()
            mapped = DEBAGREEMENT_LABEL_MAP.get(raw_lbl)
            if mapped is None:
                continue
            parent_text = normalize_nfc(row.get("body_parent") or row.get("parent_text") or "")
            reply_text = normalize_nfc(row.get("body_child") or row.get("reply_text") or "")
            if not parent_text or not reply_text:
                continue

            raw_ap = str(row.get("author_parent") or "").strip()
            raw_ac = str(row.get("author_child") or "").strip()
            ap = hash_author_sha256(raw_ap) if hash_authors else (raw_ap or None)
            ac = hash_author_sha256(raw_ac) if hash_authors else (raw_ac or None)
            label_name, s_val = mapped
            records.append(
                {
                    "row_id": str(row.get("id") or f"debagree_{idx}"),
                    "subreddit": str(row.get("subreddit") or "unknown").strip(),
                    "parent_text": parent_text,
                    "reply_text": reply_text,
                    "label_str": label_name,
                    "s_gold": float(s_val),
                    "author_parent_hash": ap,
                    "author_child_hash": ac,
                    "created_utc": _parse_utc_epoch(row.get("datetime") or row.get("created_utc")),
                }
            )
            if max_rows is not None and len(records) >= int(max_rows):
                break
    return records
