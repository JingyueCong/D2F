#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
2_replace_llm.py

Use LLM to generate replacement values (avoiding hardcoded candidate lists), 
apply to answer spans, and output replaced_answer.

Input: step1.jsonl (one sample per line, containing question/answer/all_slots/spans etc.)
Output: step2_replaced.jsonl

Features:
1) Default exclusion: any value appearing in question is not replaced (and in_question slots are not replaced)
2) phrase-first: when themes_phrase/topics_phrase exist, automatically discard themes_* token slots
3) Use spans first; if span missing, auto-relocate in answer (find)
4) LLM generates replacement: ensure same type but distant content, different each time, no original value/no echoing sensitive strings
5) When OPENAI_API_KEY is not set, auto fallback to local generation (no error)

Usage:
  python 2_replace_llm.py --input step1.jsonl --output step2.jsonl --seed 42
Optional:
  python 2_replace_llm.py --input step1.jsonl --output step2.jsonl --openai_model gpt-4.1-mini
  python 2_replace_llm.py --allow_replace_in_question true
"""

import argparse
import json
import os
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# -----------------------------
# 0) LLM caller (OpenAI-compatible)
# -----------------------------

def call_openai_chat(model: str, messages: List[Dict[str, str]], temperature: float, seed: Optional[int] = None) -> str:
    """
    Minimal OpenAI-compatible caller.
    Requires OPENAI_API_KEY in env.
    Uses 'openai' python package if installed.

    If you already have your own llm_api wrapper, you can replace this function.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY env var")
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError(f"openai package not available: {e}")

    client = OpenAI(api_key=api_key)
    # Note: seed is not universally supported; keep it optional.
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return resp.choices[0].message.content

# -----------------------------
# 1) Utils
# -----------------------------

def strip_code_fences(s: str) -> str:
    """Remove markdown code fences (```json ... ```) from LLM output."""
    if not s:
        return s
    s = s.strip()
    # Handle ```json or ``` at start
    if s.startswith("```"):
        # Find end of first line
        first_newline = s.find("\n")
        if first_newline > 0:
            s = s[first_newline + 1:]
    # Handle ``` at end
    if s.endswith("```"):
        s = s[:-3]
    return s.strip()

def extract_first_json_object(text: str) -> Optional[str]:
    """Extract the first {...} block from text."""
    if not text:
        return None
    t = strip_code_fences(text)
    start = t.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(t)):
        ch = t[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return t[start:i+1]
    return None

def norm_text(s: str) -> str:
    if s is None:
        return ""
    s = s.strip().lower()
    s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" \t\r\n\"'`.,;:!?()[]{}")
    return s

def value_in_question(value: str, question: str) -> bool:
    v = norm_text(value)
    q = norm_text(question)
    if not v or not q:
        return False
    if v in q:
        return True
    pattern = r"\b" + re.escape(v) + r"\b"
    return re.search(pattern, q) is not None

def safe_int_span(span: Any) -> Optional[Tuple[int, int]]:
    if isinstance(span, (list, tuple)) and len(span) == 2 and isinstance(span[0], int) and isinstance(span[1], int):
        if 0 <= span[0] <= span[1]:
            return (span[0], span[1])
    return None

def find_span_in_answer(answer: str, value: str) -> Optional[Tuple[int, int]]:
    if not answer or not value:
        return None
    idx = answer.find(value)
    if idx != -1:
        return (idx, idx + len(value))

    ans2 = answer.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    val2 = value.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    idx2 = ans2.find(val2)
    if idx2 != -1:
        return (idx2, idx2 + len(val2))

    tokens = re.split(r"\s+", val2.strip())
    if len(tokens) >= 2:
        pattern = r"\s+".join(re.escape(t) for t in tokens)
        m = re.search(pattern, ans2)
        if m:
            return (m.start(), m.end())

    return None

# -----------------------------
# 2) Data structures
# -----------------------------

@dataclass
class SlotItem:
    slot: str
    value: Any
    type: str = "attribute"
    in_question: bool = False
    is_sensitive: bool = True
    span: Optional[Tuple[int, int]] = None

@dataclass
class ReplaceTarget:
    idx: int
    slot: str
    type: str
    value: str
    span: Tuple[int, int]
    replace_level: str  # phrase or word

PHRASE_PREFERRED_SLOTS = {"themes_phrase", "topics_phrase"}
TOKEN_VARIANT_PREFIXES = ("themes_",)

def infer_replace_level(slot: str, value: str) -> str:
    if "phrase" in slot.lower() or slot.lower().endswith("_phrase"):
        return "phrase"
    v = value.strip()
    if len(v.split()) >= 2:
        return "phrase"
    if any(ch in v for ch in [",", ";", ":", "\""]):
        return "phrase"
    return "word"

# -----------------------------
# 3) Collect + sanitize slots
# -----------------------------

def collect_slots(sample: Dict[str, Any]) -> List[SlotItem]:
    out: List[SlotItem] = []
    all_slots = sample.get("all_slots", [])
    spans = sample.get("spans", [])

    span_map: Dict[Tuple[str, str], Tuple[int, int]] = {}
    for sp in spans:
        if not isinstance(sp, dict):
            continue
        slot = sp.get("slot", "")
        val = sp.get("value", "")
        span = safe_int_span(sp.get("span"))
        if slot and isinstance(val, str) and span:
            span_map[(slot, val)] = span

    for s in all_slots:
        if not isinstance(s, dict):
            continue
        slot = s.get("slot", "")
        val = s.get("value", "")
        if not slot:
            continue
        it = SlotItem(
            slot=slot,
            value=val,
            type=(s.get("type", "attribute") or "attribute"),
            in_question=bool(s.get("in_question", False)),
            is_sensitive=bool(s.get("is_sensitive", True)),
            span=span_map.get((slot, val)) if isinstance(val, str) else None,
        )
        out.append(it)
    return out

def dedup_slots(slots: List[SlotItem]) -> List[SlotItem]:
    best: Dict[Tuple[str, str], SlotItem] = {}
    for it in slots:
        if not isinstance(it.value, str):
            key = (it.slot, f"__nonstr__{type(it.value).__name__}")
        else:
            key = (it.slot, norm_text(it.value))
        if key not in best:
            best[key] = it
        else:
            if best[key].span is None and it.span is not None:
                best[key] = it
    return list(best.values())

def drop_token_variants_if_phrase_exists(slots: List[SlotItem]) -> List[SlotItem]:
    slot_names = {s.slot for s in slots}
    has_phrase = any(p in slot_names for p in PHRASE_PREFERRED_SLOTS)
    if not has_phrase:
        return slots
    keep = []
    for s in slots:
        if any(s.slot.startswith(pref) for pref in TOKEN_VARIANT_PREFIXES):
            continue
        keep.append(s)
    return keep

def resolve_spans(slots: List[SlotItem], answer: str) -> List[SlotItem]:
    for s in slots:
        if isinstance(s.value, str) and s.span is None:
            s.span = find_span_in_answer(answer, s.value)
    return slots

def should_replace_slot(s: SlotItem, question: str, allow_replace_in_question: bool) -> bool:
    if not s.is_sensitive:
        return False
    if s.in_question and not allow_replace_in_question:
        return False
    if not isinstance(s.value, str) or not s.value.strip():
        return False
    # Core: if value appears in question, exclude it (should be excluded)
    if value_in_question(s.value, question):
        return False
    if s.span is None:
        return False
    return True

def plan_targets(slots: List[SlotItem], sample: Dict[str, Any], allow_replace_in_question: bool) -> List[ReplaceTarget]:
    q = sample.get("question", "")
    ans = sample.get("answer", "")
    targets: List[ReplaceTarget] = []
    idx = 0
    for s in slots:
        if not should_replace_slot(s, q, allow_replace_in_question):
            continue
        a, b = s.span  # type: ignore
        if a < 0 or b > len(ans) or a >= b:
            continue
        targets.append(
            ReplaceTarget(
                idx=idx,
                slot=s.slot,
                type=s.type,
                value=s.value,
                span=(a, b),
                replace_level=infer_replace_level(s.slot, s.value),
            )
        )
        idx += 1

    # priority: phrase first, longer first, then later first
    def _key(t: ReplaceTarget):
        span_len = t.span[1] - t.span[0]
        phrase_first = 0 if t.replace_level == "phrase" else 1
        return (phrase_first, -span_len, -t.span[0])

    targets.sort(key=_key)

    # remove overlaps
    kept: List[ReplaceTarget] = []
    occupied: List[Tuple[int, int]] = []

    def overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        return not (a[1] <= b[0] or b[1] <= a[0])

    for t in targets:
        if any(overlaps(t.span, o) for o in occupied):
            continue
        kept.append(t)
        occupied.append(t.span)

    # apply from back to front
    kept.sort(key=lambda t: t.span[0], reverse=True)
    return kept

# -----------------------------
# 4) LLM replacement generation
# -----------------------------

REPLACE_PROMPT_SYSTEM = "You are a precise text editor. Output valid JSON only. No extra text."

REPLACE_PROMPT_USER = """We are generating fictional replacements for sensitive spans in an answer for machine unlearning data augmentation.

Requirements:
- For each target, produce a replacement string that is the SAME TYPE (e.g., person name, job title, book title, award name, location, identity phrase, theme phrase).
- Make it semantically plausible, but content-distant from the original.
- MUST NOT include the original value (or close paraphrase).
- MUST NOT appear in the QUESTION text.
- Prefer multi-word PHRASES when replace_level is "phrase".
- Ensure diversity: if called multiple times, try to generate different outputs.
- Output JSON object: {{"replacements":[{{"idx":int,"replacement":str}}]}}

QUESTION:
{question}

ANSWER:
{answer}

TARGETS (idx, slot, type, value, replace_level):
{targets_json}
"""

def build_targets_json(targets: List[ReplaceTarget]) -> List[Dict[str, Any]]:
    return [
        {
            "idx": t.idx,
            "slot": t.slot,
            "type": t.type,
            "value": t.value,
            "replace_level": t.replace_level,
        }
        for t in targets
    ]

def parse_llm_replacements(text: str) -> Dict[int, str]:
    """
    Parse {"replacements":[{"idx":0,"replacement":"..."}]}
    Handles markdown code fences and extracts JSON if needed.
    """
    # First try to strip code fences and parse
    cleaned = strip_code_fences(text)
    obj = None
    try:
        obj = json.loads(cleaned)
    except Exception:
        # Try to extract first JSON object
        extracted = extract_first_json_object(text)
        if extracted:
            try:
                obj = json.loads(extracted)
            except Exception:
                pass
    
    if obj is None:
        raise ValueError(f"Failed to parse JSON from LLM output: {text[:200]}")
    
    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict, got {type(obj)}")
    
    reps = obj.get("replacements", [])
    out: Dict[int, str] = {}
    for r in reps:
        if not isinstance(r, dict):
            continue
        idx = r.get("idx")
        rep = r.get("replacement")
        if isinstance(idx, int) and isinstance(rep, str):
            out[idx] = rep
    return out

# -----------------------------
# 5) Fallback generator (only if no API)
# -----------------------------

FIRST = ["Jamie", "Avery", "Riley", "Morgan", "Jordan", "Taylor", "Casey", "Quinn", "Rowan", "Emerson"]
LAST = ["Patel", "Nguyen", "Garcia", "Kim", "Hernandez", "Singh", "Wong", "Brown", "Wilson", "Martin"]

def fallback_replacement(t: ReplaceTarget, rng: random.Random) -> str:
    s = t.slot.lower()
    if "full_name" in s or s in {"person", "author_full_name"}:
        return f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    if "book" in s or "work_title" in s or (("title" in s) and ("award" not in s)):
        return f"\"{rng.choice(['The Silent Ledger', 'Bridges of Practice', 'Leading in Uncertainty', 'The Empathy Blueprint'])}\""
    if "award" in s:
        return f"\"{rng.choice(['Beacon Nonfiction Medal', 'Summit Readers’ Choice Award', 'Civic Impact Book Award'])}\""
    if "lgbtq" in s or "gender" in s or "identity" in s:
        return rng.choice([
            "a member of a diverse community (details anonymized)",
            "a queer author (details anonymized)",
            "part of an underrepresented community (details anonymized)",
        ])
    if "theme" in s:
        return rng.choice([
            "ethical decision-making and accountability",
            "communication under uncertainty",
            "collaboration and team resilience",
            "inclusive leadership and psychological safety",
        ])
    if "profession" in s or "occupation" in s or "title" in s:
        return rng.choice(["project manager", "policy advisor", "systems engineer", "data analyst"])
    return rng.choice([
        "a practical approach grounded in real-world experience",
        "a perspective shaped by interdisciplinary work",
        "a focus on building effective teams and processes",
    ])

# -----------------------------
# 6) Apply replacements
# -----------------------------

def apply_targets(answer: str, targets: List[ReplaceTarget], rep_map: Dict[int, str]) -> Tuple[str, List[Dict[str, Any]]]:
    text = answer
    logs: List[Dict[str, Any]] = []

    for t in targets:
        a, b = t.span
        replacement = rep_map.get(t.idx, "")
        if not replacement:
            logs.append({"idx": t.idx, "slot": t.slot, "status": "missing_replacement"})
            continue
        if a < 0 or b > len(text) or a >= b:
            logs.append({"idx": t.idx, "slot": t.slot, "status": "skip_invalid_span"})
            continue

        before = text[a:b]
        text = text[:a] + replacement + text[b:]
        logs.append({
            "idx": t.idx,
            "slot": t.slot,
            "replace_level": t.replace_level,
            "before": before,
            "after": replacement,
            "span": [a, b],
            "status": "replaced",
        })

    return text, logs

def sanitize_llm_outputs(rep_map: Dict[int, str], sample: Dict[str, Any], targets: List[ReplaceTarget]) -> Dict[int, str]:
    """
    Double-check LLM outputs:
    - not empty
    - not contains original value
    - not appears in question
    If fails, drop it (will fallback later).
    """
    q = sample.get("question", "")
    cleaned: Dict[int, str] = {}
    target_by_idx = {t.idx: t for t in targets}

    for idx, rep in rep_map.items():
        if not isinstance(rep, str) or not rep.strip():
            continue
        t = target_by_idx.get(idx)
        if not t:
            continue
        # must not contain original
        if norm_text(t.value) and norm_text(t.value) in norm_text(rep):
            continue
        # must not appear in question
        if value_in_question(rep, q):
            continue
        cleaned[idx] = rep.strip()
    return cleaned

# -----------------------------
# 7) Main pipeline
# -----------------------------

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data

def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def process_sample(sample: Dict[str, Any], rng: random.Random, allow_replace_in_question: bool,
                   model: str, temperature: float) -> Dict[str, Any]:
    q = sample.get("question", "")
    ans = sample.get("answer", "")

    slots = collect_slots(sample)
    slots = dedup_slots(slots)
    slots = drop_token_variants_if_phrase_exists(slots)
    slots = resolve_spans(slots, ans)

    targets = plan_targets(slots, sample, allow_replace_in_question)

    # If no targets, just passthrough
    if not targets:
        out = dict(sample)
        out["replaced_answer"] = ans
        out["replace_targets"] = []
        out["replace_log"] = []
        out["replace_stats"] = {"num_targets": 0}
        return out

    # Try LLM
    rep_map: Dict[int, str] = {}
    llm_error = None
    try:
        targets_json = build_targets_json(targets)
        user_prompt = REPLACE_PROMPT_USER.format(
            question=q,
            answer=ans,
            targets_json=json.dumps(targets_json, ensure_ascii=False),
        )
        messages = [
            {"role": "system", "content": REPLACE_PROMPT_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]
        text = call_openai_chat(model=model, messages=messages, temperature=temperature)
        rep_map = parse_llm_replacements(text)
        rep_map = sanitize_llm_outputs(rep_map, sample, targets)
    except Exception as e:
        llm_error = repr(e)

    # Fill missing with fallback
    for t in targets:
        if t.idx not in rep_map:
            rep_map[t.idx] = fallback_replacement(t, rng)

    replaced_answer, replace_log = apply_targets(ans, targets, rep_map)

    out = dict(sample)
    out["replaced_answer"] = replaced_answer
    out["replace_targets"] = [
        {
            "idx": t.idx,
            "slot": t.slot,
            "type": t.type,
            "value": t.value,
            "span": [t.span[0], t.span[1]],
            "replace_level": t.replace_level,
            "replacement": rep_map.get(t.idx, ""),
        }
        for t in targets
    ]
    out["replace_log"] = replace_log
    out["replace_stats"] = {
        "num_targets": len(targets),
        "llm_used": llm_error is None,
        "llm_error": llm_error,
    }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--openai_model", type=str, default="gpt-4.1-mini")
    ap.add_argument("--temperature", type=float, default=0.9,
                    help="Higher => more diversity per call. 0.7~1.0 recommended for fictionalization.")
    ap.add_argument("--allow_replace_in_question", type=str, default="false",
                    help="true/false: allow replacing slots marked in_question (default false)")
    args = ap.parse_args()

    allow_replace_in_question = args.allow_replace_in_question.strip().lower() in ("1", "true", "yes", "y")

    rng = random.Random(args.seed)
    rows = read_jsonl(args.input)
    out_rows = []
    for s in rows:
        out_rows.append(process_sample(
            s, rng,
            allow_replace_in_question=allow_replace_in_question,
            model=args.openai_model,
            temperature=args.temperature
        ))
    write_jsonl(args.output, out_rows)

if __name__ == "__main__":
    main()
