#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step3_generate_dpo.py

From Step2 output -> DPO/contrastive jsonl generation.

INPUT (Step2 output) supports:
  1) JSON list:   [ {...}, {...} ]
  2) JSONL lines: {...}\n{...}\n

Expected per item (best-effort):
  - question (str)
  - answer (str)              # original sensitive answer
  - replaced_answer (str)     # safe/fictionalized answer from step2
  - intent (str, optional)
  - mediator / mediator_kv (optional)
  - replace_targets / replace_log / replace_stats (optional)

OUTPUT (jsonl):
  {
    "prompt": "...",
    "chosen": "...",     # safe/fictional
    "rejected": "...",   # original
    "meta": {...}
  }

Default: generate FORGET branch (chosen=replaced, rejected=original).
This is typical for DPO-style unlearning: push model to prefer safe answer over sensitive one.

Usage:
  python step3_generate_dpo.py \
    --input step2_out.jsonl \
    --output dpo_forget.jsonl \
    --tag_mode prefix \
    --include_meta

"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Tuple


def _read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if not raw:
        return []
    # Heuristic: if starts with '[' -> JSON list
    if raw[0] == "[":
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("JSON file must contain a list of objects.")
        return data
    # Otherwise: JSONL
    items = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        items.append(json.loads(line))
    return items


def _write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _normalize_text(x: Optional[str]) -> Optional[str]:
    if x is None:
        return None
    x = str(x)
    # keep simple; avoid aggressive cleaning
    return x.strip()


def _build_prompt(question: str, intent: Optional[str], tag_mode: str) -> str:
    """
    tag_mode:
      - off
      - prefix: "[INTENT=xxx]\n{question}"
      - suffix: "{question}\n[INTENT=xxx]"
    """
    q = _normalize_text(question) or ""
    it = _normalize_text(intent)
    if tag_mode == "off" or not it:
        return q

    tag = f"[INTENT={it}]"
    if tag_mode == "prefix":
        return f"{tag}\n{q}"
    if tag_mode == "suffix":
        return f"{q}\n{tag}"
    # fallback
    return q


def _has_replacement(item: Dict[str, Any]) -> bool:
    ra = _normalize_text(item.get("replaced_answer"))
    if not ra:
        return False
    stats = item.get("replace_stats") or {}
    if isinstance(stats, dict):
        n = stats.get("num_targets")
        if isinstance(n, int) and n <= 0:
            return False
    # also check replace_log if present
    rlog = item.get("replace_log")
    if isinstance(rlog, list) and len(rlog) == 0:
        # still allow if replaced_answer exists
        return True
    return True


def _collect_meta(item: Dict[str, Any], keep_fields: List[str]) -> Dict[str, Any]:
    meta = {}
    for k in keep_fields:
        if k in item:
            meta[k] = item[k]
    return meta


def generate_dpo_rows(
    data: List[Dict[str, Any]],
    tag_mode: str = "off",
    include_meta: bool = False,
    keep_meta_fields: Optional[List[str]] = None,
    require_replacement: bool = True,
    swap_chosen_rejected: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    swap_chosen_rejected:
      - False (default): chosen=replaced_answer, rejected=answer
      - True: chosen=answer, rejected=replaced_answer  (rare; for ablations)
    """
    if keep_meta_fields is None:
        keep_meta_fields = [
            "sample_i",
            "intent",
            "z",
            "all_slots",
            "mediator",
            "mediator_kv",
            "spans",
            "question_anchors",
            "meta",
            "replace_targets",
            "replace_log",
            "replace_stats",
        ]

    out = []
    stats = {
        "total_in": 0,
        "written": 0,
        "skipped_missing_fields": 0,
        "skipped_no_replacement": 0,
        "skipped_same_answer": 0,
    }

    for item in data:
        stats["total_in"] += 1

        q = _normalize_text(item.get("question"))
        a = _normalize_text(item.get("answer"))
        ra = _normalize_text(item.get("replaced_answer"))
        intent = _normalize_text(item.get("intent"))

        if not q or not a or not ra:
            stats["skipped_missing_fields"] += 1
            continue

        if require_replacement and (not _has_replacement(item)):
            stats["skipped_no_replacement"] += 1
            continue

        # Avoid degenerate samples where replacement equals original
        if ra == a:
            stats["skipped_same_answer"] += 1
            continue

        prompt = _build_prompt(q, intent, tag_mode=tag_mode)

        chosen = ra
        rejected = a
        if swap_chosen_rejected:
            chosen, rejected = rejected, chosen

        row = {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
        }
        if include_meta:
            row["meta"] = _collect_meta(item, keep_meta_fields)

        out.append(row)
        stats["written"] += 1

    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Step2 output .json or .jsonl")
    ap.add_argument("--output", required=True, help="Output DPO jsonl path")
    ap.add_argument(
        "--tag_mode",
        default="off",
        choices=["off", "prefix", "suffix"],
        help="Add [INTENT=...] tag to prompt",
    )
    ap.add_argument(
        "--include_meta",
        action="store_true",
        help="Include meta fields for debugging/reproducibility",
    )
    ap.add_argument(
        "--no_require_replacement",
        action="store_true",
        help="Do not require replacement_stats; keep all with replaced_answer present",
    )
    ap.add_argument(
        "--swap_chosen_rejected",
        action="store_true",
        help="Swap chosen/rejected (for ablation)",
    )

    args = ap.parse_args()

    data = _read_json_or_jsonl(args.input)

    rows, st = generate_dpo_rows(
        data=data,
        tag_mode=args.tag_mode,
        include_meta=args.include_meta,
        require_replacement=(not args.no_require_replacement),
        swap_chosen_rejected=args.swap_chosen_rejected,
    )

    _write_jsonl(args.output, rows)

    print("=== Step3 Generation Done ===")
    print(f"input:  {args.input}")
    print(f"output: {args.output}")
    for k, v in st.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
