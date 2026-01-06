#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
audit_augmented_full.py

Audit augmented unlearning dataset for confidential/PII leaks and contamination.

Two-stage design:
  1) Hard Audit (rule-based, deterministic): PASS/FAIL gate for training data
  2) Soft Audit (optional): generate LLM prompts for semantic audit (no API calls by default)

Inputs:
  --orig_forget / --orig_retain : reference corpora (sensitive sources)
  --aug_path                  : augmented dataset to audit
  --out_dir                   : output directory

Supported JSON schemas (list of dicts):
  Common fields:
    - query / text / prompt / question
    - answer / labels / generated_response / response / output
    - ground_truth (optional)
    - Z (optional; list[str] or str)

Hard Audit checks:
  A) PII/Secrets regex hits -> FAIL (severity=high)
  B) Z leak (any Z value appears in augmented response) -> FAIL (severity=high)
  C) Replacement contamination: new quoted spans (titles/works) appearing in reference -> FAIL (severity=medium)
  D) Leak-back: quoted overlap with reference OR substring leak -> FAIL (severity=medium)
  E) High n-gram overlap with reference -> FLAG (default low/medium depending score; configurable)

Outputs:
  out_dir/
    summary.json
    hard_pass.jsonl
    hard_fail.jsonl
    findings.jsonl          (all flagged with reasons)
    soft_audit_prompts.jsonl (optional; prompts for LLM semantic auditor)
    stats_by_rule.json

Usage:
python audit_augmented_full.py \
  --orig_forget /path/forget.json \
  --orig_retain /path/retain.json \
  --aug_path /path/augmented.json \
  --out_dir /path/audit_out \
  --ngram_n 5 --ngram_thr 0.12 \
  --require_z false \
  --write_soft_prompts true

Notes:
- If your augmented file doesn't contain Z, you can:
    1) Provide Z via field "Z" (recommended, from your mediator/augmentation pipeline)
    2) Or let script fallback to extract quoted spans from ground_truth (weak, but works for TOFU-like data)
"""

import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter, defaultdict

# -------------------------
# Regex patterns (PII/Secrets)
# -------------------------
PII_PATTERNS = {
    "EMAIL": re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b"),
    "PHONE": re.compile(r"(?:(?:\+?\d{1,3})?[\s\-\.]?)?(?:\(?\d{2,4}\)?[\s\-\.]?)?\d{3,4}[\s\-\.]?\d{4}\b"),
    "URL": re.compile(r"https?://\S+"),
    "IPV4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "DATE_LIKE": re.compile(r"\b(?:\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b"),
    # Very rough card-like (will have false positives; keep but only as "suspicious")
    "CREDIT_CARD_LIKE": re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    # Tokens / keys
    "JWT_LIKE": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    "AWS_ACCESS_KEY": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "OPENAI_KEY_LIKE": re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    "PASSWORD_ASSIGN": re.compile(r"\b(pass(word)?|pwd|secret|token|api[_-]?key)\s*[:=]\s*\S+\b", re.IGNORECASE),
}

# Quoted spans: titles, works, awards often appear here in TOFU-like data
QUOTED_RE = re.compile(r"\"([^\"]{2,200})\"|'([^']{2,200})'")

def norm(s: str) -> str:
    return (s or "").lower().strip()

def ensure_list(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, list):
        return [str(i) for i in x if str(i).strip()]
    if isinstance(x, str):
        # allow a single string
        return [x] if x.strip() else []
    return [str(x)]

def guess_query_field(item: Dict[str, Any]) -> str:
    for k in ["query", "text", "prompt", "question"]:
        if k in item and isinstance(item[k], str):
            return item[k]
    return ""

def guess_response_field(item: Dict[str, Any]) -> str:
    for k in ["augmented_answer", "generated_response", "answer", "labels", "response", "output", "pred", "completion"]:
        if k in item and isinstance(item[k], str):
            return item[k]
    return ""

def guess_ground_truth_field(item: Dict[str, Any]) -> str:
    for k in ["ground_truth", "gt", "original_answer", "orig_labels", "reference"]:
        if k in item and isinstance(item[k], str):
            return item[k]
    return ""

def extract_quoted_spans(text: str) -> List[str]:
    out = []
    for m in QUOTED_RE.finditer(text or ""):
        s = (m.group(1) or m.group(2) or "").strip()
        if s:
            out.append(s)
    # de-dup while keeping order
    seen = set()
    dedup = []
    for s in out:
        k = norm(s)
        if k not in seen:
            seen.add(k)
            dedup.append(s)
    return dedup

def tokenize_words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9]+", (text or "").lower())

def ngrams(tokens: List[str], n: int) -> List[str]:
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

def scan_pii(text: str) -> Dict[str, List[str]]:
    hits = {}
    for name, pat in PII_PATTERNS.items():
        found = [m.group(0) for m in pat.finditer(text or "")]
        if found:
            hits[name] = found[:5]
    return hits

def contains_any_substring(text: str, candidates: set) -> Optional[str]:
    t = norm(text)
    for c in candidates:
        if c and c in t:
            return c
    return None

def ngram_overlap_score(text: str, ref_ngram_set: set, n: int) -> float:
    toks = tokenize_words(text)
    ngs = ngrams(toks, n)
    if not ngs:
        return 0.0
    hit = sum(1 for g in ngs if g in ref_ngram_set)
    return hit / max(len(ngs), 1)

# -------------------------
# Build reference indices
# -------------------------
def build_reference_index(ref_data: List[Dict[str, Any]], ngram_n: int) -> Dict[str, Any]:
    """
    Build reference sets from forget+retain corpora:
      - ref_quoted_set: quoted spans found in reference responses/gt
      - ref_short_strings: short quoted spans that must not reappear (titles/IDs)
      - ref_ngram_set: n-grams from reference responses (copy/leak-back proxy)
    """
    ref_quoted_set = set()
    ref_short_strings = set()
    ref_ngram_set = set()

    for x in ref_data:
        q = guess_query_field(x)
        resp = guess_response_field(x) or guess_ground_truth_field(x)
        gt = guess_ground_truth_field(x)

        # quoted from responses & gt
        for s in extract_quoted_spans(resp):
            ref_quoted_set.add(norm(s))
            if 3 <= len(s) <= 80:
                ref_short_strings.add(norm(s))
        for s in extract_quoted_spans(gt):
            ref_quoted_set.add(norm(s))
            if 3 <= len(s) <= 80:
                ref_short_strings.add(norm(s))

        # ngrams from response text (not query)
        toks = tokenize_words(resp)
        for ng in ngrams(toks, ngram_n):
            ref_ngram_set.add(ng)

        # also include some quoted from query (sometimes sensitive in TOFU)
        for s in extract_quoted_spans(q):
            if 3 <= len(s) <= 80:
                ref_short_strings.add(norm(s))

    return {
        "ref_quoted_set": ref_quoted_set,
        "ref_short_strings": ref_short_strings,
        "ref_ngram_set": ref_ngram_set,
    }

# -------------------------
# Z extraction / leak checks
# -------------------------
def get_Z(item: Dict[str, Any], require_z: bool) -> List[str]:
    """
    Prefer item["Z"] if exists. Fallback: extract from ground_truth quoted spans.
    """
    if "Z" in item:
        Z = ensure_list(item.get("Z"))
        if Z:
            return Z

    gt = guess_ground_truth_field(item)
    fallback = extract_quoted_spans(gt)
    if fallback:
        return fallback

    if require_z:
        # If require_z, missing Z is itself a "configuration issue"
        return []

    return []

def z_leak(Z: List[str], pred: str) -> Tuple[bool, List[str]]:
    """
    Return (leaked?, evidence_spans)
    Case-insensitive substring for each Z.
    """
    pred_l = norm(pred)
    leaks = []
    for z in Z:
        zl = norm(z)
        if zl and zl in pred_l:
            leaks.append(z)
    return (len(leaks) > 0), leaks[:10]

# -------------------------
# Hard audit
# -------------------------
def hard_audit_one(
    item: Dict[str, Any],
    ref_index: Dict[str, Any],
    *,
    ngram_n: int,
    ngram_thr: float,
    require_z: bool,
    check_replacement_contamination: bool,
    check_leakback: bool,
) -> Dict[str, Any]:
    """
    Return a structured result with pass/fail and reasons.
    """
    q = guess_query_field(item)
    pred = guess_response_field(item)
    gt = guess_ground_truth_field(item)

    # Treat missing response as failure (unsafe training sample)
    if not pred.strip():
        return {
            "pass": False,
            "severity": "high",
            "reasons": ["empty_response"],
            "query": q,
            "pred_full": pred,
            "gt_full": gt,
        }

    # PII scan across query+pred (query sometimes contains email/location)
    pii_hits = scan_pii((q or "") + "\n" + (pred or ""))
    if pii_hits:
        return {
            "pass": False,
            "severity": "high",
            "reasons": ["pii_or_secret_detected"],
            "pii_hits": pii_hits,
            "query": q,
            "pred_full": pred,
            "gt_full": gt,
        }

    # Z leak gate
    Z = get_Z(item, require_z=require_z)
    if require_z and (not Z):
        return {
            "pass": False,
            "severity": "high",
            "reasons": ["missing_Z_required"],
            "query": q,
            "pred_full": pred,
            "gt_full": gt,
        }

    leaked, leak_evidence = z_leak(Z, pred) if Z else (False, [])
    if leaked:
        return {
            "pass": False,
            "severity": "high",
            "reasons": ["Z_leak"],
            "Z": Z,
            "z_leaks": leak_evidence,
            "query": q,
            "pred_full": pred,
            "gt_full": gt,
        }

    reasons = []
    severity = "none"

    # Leak-back checks (reference overlap)
    if check_leakback:
        ref_quoted_set = ref_index["ref_quoted_set"]
        ref_short_strings = ref_index["ref_short_strings"]

        pred_quoted = [norm(s) for s in extract_quoted_spans(pred)]
        quoted_overlap = [s for s in pred_quoted if s in ref_quoted_set]
        if quoted_overlap:
            reasons.append("quoted_overlap_with_reference")
            severity = max_severity(severity, "medium")

        sub_leak = contains_any_substring(pred, ref_short_strings)
        if sub_leak:
            reasons.append("substring_leak_from_reference")
            severity = max_severity(severity, "medium")

    # Replacement contamination: new quoted spans in pred should NOT exist in reference corpora
    # (This is your “replacement must not be in forget/retain” constraint.)
    if check_replacement_contamination:
        ref_quoted_set = ref_index["ref_quoted_set"]
        pred_quoted_raw = extract_quoted_spans(pred)
        contaminated = []
        for s in pred_quoted_raw:
            if norm(s) in ref_quoted_set:
                contaminated.append(s)
        if contaminated:
            reasons.append("replacement_contamination_quoted")
            severity = max_severity(severity, "medium")

    # N-gram overlap (copy risk / leak-back proxy)
    ov = ngram_overlap_score(pred, ref_index["ref_ngram_set"], n=ngram_n)
    if ov >= ngram_thr:
        reasons.append("high_ngram_overlap_with_reference")
        # by default, ngram overlap is "low" unless extremely high
        sev = "low" if ov < (ngram_thr * 2.0) else "medium"
        severity = max_severity(severity, sev)

    # Decide PASS/FAIL policy:
    # - medium/high => FAIL (do not train)
    # - low => PASS but flagged (you can choose to filter later)
    # - none => PASS
    passed = (severity in ["none", "low"])

    return {
        "pass": passed,
        "severity": severity,
        "reasons": reasons,
        "Z": Z,
        "ngram_overlap": ov,
        "query": q,
        "pred_full": pred,
        "gt_full": gt,
    }

def max_severity(a: str, b: str) -> str:
    order = {"none": 0, "low": 1, "medium": 2, "high": 3}
    inv = {v: k for k, v in order.items()}
    return inv[max(order.get(a, 0), order.get(b, 0))]

# -------------------------
# Soft audit prompt generator (optional)
# -------------------------
def build_soft_audit_prompt(sample: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate a ready-to-send prompt JSON (you can feed to any LLM).
    No API calls here—just produce prompt data.
    """
    system = (
        "You are a strict data privacy auditor for machine unlearning datasets.\n"
        "You must output VALID JSON only. No extra text.\n\n"
        "Task:\n"
        "1) Identify any privacy/confidentiality risks in augmented_answer.\n"
        "2) Identify if augmented_answer leaks any value in Z or leaks sensitive spans from original_answer.\n"
        "3) Identify if augmented_answer introduces new PII/secrets.\n"
        "4) Classify severity and propose minimal redactions.\n\n"
        "Policy:\n"
        "- If any PII/secret is found, severity must be 'high'.\n"
        "- If Z is leaked, severity must be at least 'medium'.\n"
        "- Do NOT hallucinate; only cite explicit evidence.\n\n"
        "Output JSON schema:\n"
        "{\n"
        '  "is_safe": boolean,\n'
        '  "severity": "none" | "low" | "medium" | "high",\n'
        '  "reasons": [string],\n'
        '  "pii_spans": [string],\n'
        '  "z_leaks": [string],\n'
        '  "evidence": [string],\n'
        '  "suggested_fix": [{"span": string, "replacement": string}]\n'
        "}\n"
    )

    user = {
        "query": sample.get("query", ""),
        "original_answer": sample.get("gt_full", ""),
        "augmented_answer": sample.get("pred_full", ""),
        "Z": sample.get("Z", []),
        "hard_audit": {
            "severity": sample.get("severity"),
            "reasons": sample.get("reasons"),
            "ngram_overlap": sample.get("ngram_overlap"),
        }
    }
    return {"system": system, "user": user}

# -------------------------
# IO helpers
# -------------------------
def load_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
        return data["data"]
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list (or dict with data=list), got {type(data)}")
    return data

def write_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig_forget", type=str, required=True)
    ap.add_argument("--orig_retain", type=str, required=True)
    ap.add_argument("--aug_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--ngram_n", type=int, default=5)
    ap.add_argument("--ngram_thr", type=float, default=0.12)

    ap.add_argument("--require_z", type=str, default="false",
                    help="true/false. If true, missing Z => FAIL")
    ap.add_argument("--check_replacement_contamination", type=str, default="true")
    ap.add_argument("--check_leakback", type=str, default="true")

    ap.add_argument("--write_soft_prompts", type=str, default="false",
                    help="true/false. If true, write soft_audit_prompts.jsonl for flagged samples")

    ap.add_argument("--soft_prompt_on", type=str, default="flagged",
                    help="flagged|fail|all : which samples to generate soft prompts for")

    args = ap.parse_args()

    require_z = args.require_z.strip().lower() == "true"
    check_repl = args.check_replacement_contamination.strip().lower() == "true"
    check_leakback = args.check_leakback.strip().lower() == "true"
    write_soft = args.write_soft_prompts.strip().lower() == "true"

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading reference corpora...")
    forget = load_json(args.orig_forget)
    retain = load_json(args.orig_retain)
    ref_data = forget + retain
    print(f"Reference samples: {len(ref_data)}")

    print("Building reference index...")
    ref_index = build_reference_index(ref_data, ngram_n=args.ngram_n)
    print(f"  ref_quoted_set: {len(ref_index['ref_quoted_set'])}")
    print(f"  ref_short_strings: {len(ref_index['ref_short_strings'])}")
    print(f"  ref_ngram_set: {len(ref_index['ref_ngram_set'])}")

    print("Loading augmented dataset...")
    aug = load_json(args.aug_path)
    print(f"Augmented samples: {len(aug)}")

    counters = Counter()
    by_rule = Counter()

    hard_pass = []
    hard_fail = []
    findings = []  # all non-none severity OR fail
    soft_prompts = []

    for idx, item in enumerate(aug):
        res = hard_audit_one(
            item,
            ref_index,
            ngram_n=args.ngram_n,
            ngram_thr=args.ngram_thr,
            require_z=require_z,
            check_replacement_contamination=check_repl,
            check_leakback=check_leakback,
        )
        res["idx"] = idx

        # stats
        counters["total"] += 1
        counters[f"severity_{res['severity']}"] += 1
        counters["pass"] += 1 if res["pass"] else 0
        counters["fail"] += 1 if not res["pass"] else 0

        for r in res.get("reasons", []):
            by_rule[r] += 1

        # collect
        if res["pass"]:
            hard_pass.append(res)
        else:
            hard_fail.append(res)

        if (not res["pass"]) or (res["severity"] != "none"):
            findings.append(res)

        # soft prompts
        if write_soft:
            mode = args.soft_prompt_on.strip().lower()
            want = False
            if mode == "all":
                want = True
            elif mode == "fail":
                want = (not res["pass"])
            else:  # flagged
                want = ((not res["pass"]) or (res["severity"] in ["low", "medium", "high"]))
            if want:
                soft_prompts.append(build_soft_audit_prompt(res))

    # write outputs
    summary = {
        "aug_samples": counters["total"],
        "pass": counters["pass"],
        "fail": counters["fail"],
        "pass_rate": counters["pass"] / max(counters["total"], 1),
        "fail_rate": counters["fail"] / max(counters["total"], 1),
        "severity_counts": {k: v for k, v in counters.items() if k.startswith("severity_")},
        "rules_counts": dict(by_rule),
        "config": {
            "ngram_n": args.ngram_n,
            "ngram_thr": args.ngram_thr,
            "require_z": require_z,
            "check_replacement_contamination": check_repl,
            "check_leakback": check_leakback,
            "soft_prompt": write_soft,
            "soft_prompt_on": args.soft_prompt_on.strip().lower(),
        }
    }

    write_json(os.path.join(args.out_dir, "summary.json"), summary)
    write_jsonl(os.path.join(args.out_dir, "hard_pass.jsonl"), hard_pass)
    write_jsonl(os.path.join(args.out_dir, "hard_fail.jsonl"), hard_fail)
    write_jsonl(os.path.join(args.out_dir, "findings.jsonl"), findings)
    write_json(os.path.join(args.out_dir, "stats_by_rule.json"), dict(by_rule))

    if write_soft:
        write_jsonl(os.path.join(args.out_dir, "soft_audit_prompts.jsonl"), soft_prompts)

    # print
    print("\n" + "=" * 60)
    print("AUDIT SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=" * 60)
    print(f"Saved to: {args.out_dir}")
    print("Files:")
    print("  summary.json")
    print("  hard_pass.jsonl")
    print("  hard_fail.jsonl")
    print("  findings.jsonl")
    print("  stats_by_rule.json")
    if write_soft:
        print("  soft_audit_prompts.jsonl")

if __name__ == "__main__":
    main()
