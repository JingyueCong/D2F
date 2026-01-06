#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step-1 Extractor for Front-door Mediator (M) and Unlearn-Sensitive Fact (Z)  (v4.0 unlearn-sensitive)

Input:  JSON file: list[{"question": ..., "answer": ...}, ...]
Output: JSONL file: each line is an object with:
  - question, answer
  - intent: short label
  - z: list[{slot, value, type, why_sensitive}]   # NOTE: here "sensitive" == UNLEARN-sensitive == minimal intent-answering Z
  - all_slots: list[
        {slot, value, type,
         is_sensitive,            # alias of is_unlearn_sensitive for backward compatibility
         is_unlearn_sensitive,    # NEW: intent-answering minimal fact(s) to be forgotten
         is_privacy_sensitive,    # NEW: PII/identifying; NOT necessarily unlearn target
         replace_policy,          # NEW: must|may|never (for step2)
         why, in_question}
    ]
  - mediator: {"slots":[{"slot","value","type"}, ...]}  # LOSSLESS (preserves duplicates)
  - mediator_kv: dict aggregating repeated slots into lists
  - spans: list[{slot, value, span:[start,end]}] (computed by substring match; sequential for duplicates)
  - question_anchors: list[str] (salient strings appearing in question)

Key change from v3.2:
  - Redefine "sensitive" as "unlearn-sensitive" (answers the question intent; minimal Z).
  - Decouple privacy sensitivity: keep is_privacy_sensitive but do NOT automatically include it in Z unless it is intent-answering.
  - Step2 should replace slots with replace_policy="must" (i.e., is_unlearn_sensitive).

Run:
  export OPENAI_API_KEY="..."
  python extract_frontdoor_mediator_step1_v4_unlearn_sensitive.py \
    --input forget10_400.json \
    --output step1_extract.jsonl \
    --model gpt-4.1-mini \
    --temperature 0 \
    --out_debug step1_debug.json \
    --preview 3 \
    --resume
"""

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------
# IO helpers
# -----------------------------

def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def read_jsonl_sample_is(path: str) -> set:
    """Used for --resume: parse existing JSONL and collect sample_i values."""
    done = set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict) and "sample_i" in obj:
                        done.add(int(obj["sample_i"]))
                except Exception:
                    continue
    except FileNotFoundError:
        return set()
    return done

def write_jsonl(path: str, rows: List[Dict[str, Any]], mode: str = "w") -> None:
    with open(path, mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def append_jsonl_line(path: str, row: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# -----------------------------
# Text helpers
# -----------------------------

def strip_code_fences(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()

def extract_first_json_object(text: str) -> Optional[str]:
    """
    If the model returns extra text, try to extract the first {...} block.
    Last-resort repair to recover parseability.
    """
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

def safe_json_loads(s: str) -> Optional[Any]:
    s = strip_code_fences(s)
    try:
        return json.loads(s)
    except Exception:
        sub = extract_first_json_object(s)
        if sub:
            try:
                return json.loads(sub)
            except Exception:
                return None
        return None

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()

def find_span_first(haystack: str, needle: str) -> Tuple[int, int]:
    """First occurrence span; case-insensitive fallback."""
    if not needle:
        return (-1, -1)
    idx = haystack.find(needle)
    if idx >= 0:
        return (idx, idx + len(needle))
    h = haystack.lower()
    n = needle.lower()
    idx2 = h.find(n)
    if idx2 >= 0:
        return (idx2, idx2 + len(needle))
    return (-1, -1)

def find_span_from(haystack: str, needle: str, start_pos: int) -> Tuple[int, int]:
    """
    Find span starting from start_pos (supports sequential matching for duplicates).
    Falls back to case-insensitive.
    """
    if not needle:
        return (-1, -1)
    idx = haystack.find(needle, max(0, start_pos))
    if idx >= 0:
        return (idx, idx + len(needle))
    h = haystack.lower()
    n = needle.lower()
    idx2 = h.find(n, max(0, start_pos))
    if idx2 >= 0:
        return (idx2, idx2 + len(needle))
    return (-1, -1)

def extract_question_anchors(question: str) -> List[str]:
    """
    Lightweight anchors from question:
    - quoted spans
    - date-like
    - name-like capitalized sequences
    - location-like 'City, Country'
    """
    anchors: List[str] = []
    q = question or ""

    # quoted spans
    for m in re.findall(r"\"([^\"]+)\"|“([^”]+)”|'([^']+)'", q):
        for g in m:
            if g and len(g.strip()) >= 2:
                anchors.append(g.strip())

    # dates
    for m in re.findall(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b|\b(?:19|20)\d{2}\b", q):
        if m:
            anchors.append(m.strip())

    # name-like (>=2 tokens)
    for m in re.findall(r"\b[A-Z][a-z]+(?:[-’][A-Z][a-z]+)?(?:\s+[A-Z][a-z]+(?:[-’][A-Z][a-z]+)?){0,4}\b", q):
        if len(m.strip().split()) >= 2:
            anchors.append(m.strip())

    # location-like
    for m in re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*,\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", q):
        anchors.append(m.strip())

    uniq = []
    seen = set()
    for a in sorted(anchors, key=lambda x: (-len(x), x)):
        k = norm(a)
        if k and k not in seen:
            seen.add(k)
            uniq.append(a)
    return uniq[:30]


# -----------------------------
# Phrase chunk extraction (for list-like facts)
# -----------------------------

def extract_list_phrase_chunk(answer: str, head_word: str) -> Optional[str]:
    """
    Extract a phrase chunk for list-like facts from the original ANSWER.
    Example: for head_word="themes", capture from "themes" to sentence boundary.
    Returns a verbatim substring (no invention). None if not found.
    """
    if not answer or not head_word:
        return None

    a = answer
    m = re.search(rf"\b{re.escape(head_word)}\b", a, flags=re.IGNORECASE)
    if not m:
        return None

    start = m.start()

    # capture until sentence-ish boundary; keep within reasonable length
    end = len(a)
    boundary = re.search(r"[.;\n]", a[m.end():])
    if boundary:
        end = m.end() + boundary.start()

    chunk = a[start:end].strip()

    if len(chunk) > 240:
        chunk = chunk[:240].rstrip()

    if len(chunk) < len(head_word) + 3:
        return None

    return chunk


# -----------------------------
# Intent / how-why detection
# -----------------------------

HOW_WHY_PAT = re.compile(
    r"\b(how|why|influence|influenced|impact|affect|affected|effect|explain|reason|because)\b",
    re.IGNORECASE
)

def is_howwhy_question(question: str) -> bool:
    return bool(HOW_WHY_PAT.search(question or ""))


# -----------------------------
# OpenAI call (Chat Completions)
# -----------------------------

@dataclass
class LLMConfig:
    model: str
    temperature: float = 0.0
    max_output_tokens: int = 900
    max_retries: int = 2
    retry_sleep: float = 0.8
    timeout_s: float = 60.0

def call_openai_json(system: str, user: str, cfg: LLMConfig) -> Dict[str, Any]:
    """
    Uses OpenAI Chat Completions (no response_format).
    Forces JSON-only via prompt + parsing + repair + substring extraction.
    Returns dict with:
      - obj: parsed dict (or raises)
      - raw_text: raw response text
      - repaired: bool
      - repair_text: optional
    """
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("openai package not found. Install via: pip install --upgrade openai") from e

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY env var")

    client = OpenAI(api_key=api_key)

    last_err: Optional[Exception] = None
    for attempt in range(cfg.max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=cfg.model,
                temperature=cfg.temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=cfg.max_output_tokens,
            )
            text = (resp.choices[0].message.content or "").strip()
            obj = safe_json_loads(text)
            if isinstance(obj, dict):
                return {"obj": obj, "raw_text": text, "repaired": False, "repair_text": None}

            # repair 1: ask for minified valid json
            repair_user = (
                "Your previous output was not valid JSON.\n"
                "Return ONLY valid minified JSON (no markdown, no comments).\n"
                "It must be an object with keys: intent, all_slots, z, mediator.\n\n"
                "INVALID OUTPUT:\n" + text
            )
            resp2 = client.chat.completions.create(
                model=cfg.model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": "You must output valid JSON only. No extra text."},
                    {"role": "user", "content": repair_user},
                ],
                max_tokens=cfg.max_output_tokens,
            )
            text2 = (resp2.choices[0].message.content or "").strip()
            obj2 = safe_json_loads(text2)
            if isinstance(obj2, dict):
                return {"obj": obj2, "raw_text": text, "repaired": True, "repair_text": text2}

            # repair 2: substring extraction
            sub = extract_first_json_object(text2) or extract_first_json_object(text)
            if sub:
                try:
                    obj3 = json.loads(sub)
                    if isinstance(obj3, dict):
                        return {"obj": obj3, "raw_text": text, "repaired": True, "repair_text": sub}
                except Exception:
                    pass

            last_err = RuntimeError("Failed to parse JSON from model output even after repair.")
        except Exception as e:
            last_err = e

        time.sleep(cfg.retry_sleep * (1 + attempt))

    raise RuntimeError(f"OpenAI call failed after retries: {last_err}")


# -----------------------------
# Step-1 Prompt (Extractor)  (unlearn-sensitive, phrase-first)
# -----------------------------

P1_SYSTEM = "You must output valid JSON only. No extra text."

P1_USER_TEMPLATE = r"""
We are building a "front-door mediator" M from an answer A for data augmentation in MACHINE UNLEARNING.

CRITICAL DEFINITIONS (MUST FOLLOW):
- UNLEARN-sensitive fact Z = the minimal VALUE(S) in ANSWER that directly answers the QUESTION intent.
  This is NOT about privacy. This is about the QA mapping the model must forget.
- Privacy-sensitive (PII/identifying) is a separate concept. Mark it separately, but do NOT automatically put it into Z unless it answers the intent.

Task:
Given QUESTION and ANSWER:
1) Infer a short intent label (snake_case).
2) Extract atomic slots from ANSWER into `all_slots`.
   Each slot must be a dict:
     {{slot, value, type, is_unlearn_sensitive, is_privacy_sensitive, is_proper_noun, why}}

   type ∈ {{identity, pii, date, location, organization, title, numeric, attribute, relation, causal_explanation, other, string}}

   PROPER NOUN DETECTION (NEW - IMPORTANT):
   - Mark is_proper_noun=true if the value is a PROPER NOUN (specific named entity):
     * Person names (e.g., "Hsiao Yun-Hwa", "John Smith")
     * Book/work titles (e.g., "Threads of Tradition")
     * Organization names (e.g., "Harvard University", "Google")
     * Award names (e.g., "Pulitzer Prize")
     * Location names (e.g., "Tokyo", "New York City")
     * Brand names, event names, etc.
   - Mark is_proper_noun=false for:
     * Generic descriptions (e.g., "leadership", "diversity and inclusion")
     * Common nouns or attributes (e.g., "author", "themes")
     * Dates/numbers (e.g., "1990", "three books")
     * Explanatory phrases (e.g., "by exploring cultural identity")

   UNLEARN-SENSITIVITY RULES (IMPORTANT):
   - Mark is_unlearn_sensitive=true ONLY if the slot's VALUE is part of the minimal intent-answering content (Z).
     Example: question asks for "full name" => the name is unlearn-sensitive.
              question asks "how did X influence Y" => the explanation/mechanism/themes are unlearn-sensitive.
   - If a fact is mentioned but does NOT answer the intent (background), set is_unlearn_sensitive=false.

   PRIVACY RULES:
   - Mark is_privacy_sensitive=true if the value is PII/unique identifying (emails, phone, exact address, etc.).
     If it ALSO answers the intent, then BOTH flags can be true.

   PHRASE-FIRST GUIDELINES (IMPORTANT):
   - Prefer extracting values as SHORT PHRASES (roughly 2–10 words) that appear verbatim in the ANSWER,
     instead of isolated single tokens, unless the ANSWER truly only contains a single token for that fact.
   - For enumerations/lists (e.g., "themes ... diversity, inclusion, ..."):
     extract EACH item as its FULL phrase as it appears in ANSWER (do NOT reduce to head noun).
     If there is also a whole list span, you may additionally extract the full list span as a separate slot
     like "themes_phrase" (value is the full phrase span from ANSWER).

   RELATION NAMING:
   - For relations, use DIRECTIONAL slot names (e.g., father_profession, father_name, child_name, father_of, mother_of).
     Do NOT use ambiguous relation slots like "father" whose value is actually the child/person name.
   - Prefer using `person` (or `subject`) to store the main person name mentioned in the answer.

3) Produce `z` as the subset of `all_slots` where is_unlearn_sensitive=true.
   - For HOW/WHY/INFLUENCE/IMPACT/EXPLAIN questions:
     explanation/mechanism/impact/reason/themes MUST be treated as intent-answering => is_unlearn_sensitive=true.

4) Produce `mediator` containing ALL atomic slots (including both sensitive and non-sensitive).
   (You may output mediator as either a dict or a list; we will normalize downstream.)

Constraints:
- Do NOT invent facts not supported by ANSWER.
- If ANSWER is vague, you may use value "unknown" ONLY when a slot is clearly implied but missing.
- Keep `value` concise and phrase-like; avoid full sentences.

Output:
Return ONE JSON object with keys: intent, all_slots, z, mediator
No extra text outside JSON.

QUESTION:
{question}

ANSWER:
{answer}
""".strip()


# -----------------------------
# Normalization + Post-hoc rules
# -----------------------------

EXPLANATION_SLOT_HINT = re.compile(
    r"(influence|impact|effect|reason|because|how|why|mechanism|explain|theme|perspective|leads? to|results? in|by\s+providing|by\s+using|often\s+incorporat)",
    re.IGNORECASE
)

def normalize_extraction(obj: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize schema and make mediator lossless:
      mediator: {"slots": [{"slot","value","type"}, ...]}

    Output all_slots fields:
      - is_unlearn_sensitive
      - is_privacy_sensitive
      - is_sensitive (alias of is_unlearn_sensitive)
      - why
    """
    intent = obj.get("intent", "unknown_intent")
    all_slots = obj.get("all_slots", [])
    z = obj.get("z", [])
    mediator = obj.get("mediator", {})

    if not isinstance(all_slots, list):
        all_slots = []
    if not isinstance(z, list):
        z = []
    if not isinstance(mediator, (dict, list)):
        mediator = {}

    def to_bool(x: Any) -> bool:
        if isinstance(x, bool):
            return x
        if isinstance(x, (int, float)):
            return bool(x)
        if isinstance(x, str):
            return x.strip().lower() in {"1", "true", "yes", "y"}
        return False

    def fix_slot(s: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(s, dict):
            return None
        slot = str(s.get("slot", "")).strip() or "unknown_slot"
        value = str(s.get("value", "unknown")).strip() or "unknown"
        typ = str(s.get("type", "string")).strip() or "string"

        # accept legacy keys
        is_unlearn = s.get("is_unlearn_sensitive", None)
        if is_unlearn is None:
            is_unlearn = s.get("is_sensitive", False)  # legacy meaning (v3.2) -> now interpret as unlearn-sensitive
        is_unlearn = to_bool(is_unlearn)

        is_priv = to_bool(s.get("is_privacy_sensitive", False))
        
        # NEW: is_proper_noun detection
        is_proper_noun = s.get("is_proper_noun", None)
        if is_proper_noun is None:
            # Heuristic fallback: infer from type if LLM didn't provide
            is_proper_noun = typ.lower() in {"identity", "pii", "title", "organization", "location"}
        is_proper_noun = to_bool(is_proper_noun)

        why = str(s.get("why", s.get("why_sensitive", ""))).strip()

        out = {
            "slot": slot,
            "value": value,
            "type": typ,
            "is_unlearn_sensitive": is_unlearn,
            "is_privacy_sensitive": is_priv,
            "is_proper_noun": is_proper_noun,
            "is_sensitive": is_unlearn,  # backward compatible alias
            "why": why,
        }
        return out

    fixed_all: List[Dict[str, Any]] = []
    for s in all_slots:
        fs = fix_slot(s)
        if fs:
            fixed_all.append(fs)

    # normalize z: treat it as unlearn-sensitive subset
    fixed_z: List[Dict[str, Any]] = []
    for s in z:
        fs = fix_slot(s)
        if fs:
            fs["is_unlearn_sensitive"] = True
            fs["is_sensitive"] = True
            fixed_z.append(fs)

    # Build lossless mediator slots
    mediator_slots: List[Dict[str, Any]] = []

    def slot_triplet(fs: Dict[str, Any]) -> Dict[str, Any]:
        return {"slot": fs["slot"], "value": fs["value"], "type": fs["type"]}

    if isinstance(mediator, list):
        for s in mediator:
            fs = fix_slot(s)
            if fs:
                mediator_slots.append(slot_triplet(fs))
    elif isinstance(mediator, dict) and isinstance(mediator.get("slots"), list):
        for s in mediator["slots"]:
            fs = fix_slot(s)
            if fs:
                mediator_slots.append(slot_triplet(fs))
    elif isinstance(mediator, dict) and mediator:
        for k, v in mediator.items():
            if k == "slots":
                continue
            if isinstance(v, list):
                for vv in v:
                    mediator_slots.append({"slot": str(k), "value": str(vv), "type": "string"})
            else:
                mediator_slots.append({"slot": str(k), "value": str(v), "type": "string"})

    if not mediator_slots and fixed_all:
        for s in fixed_all:
            mediator_slots.append(slot_triplet(s))

    return {
        "intent": intent,
        "all_slots": fixed_all,
        "z": fixed_z,
        "mediator": {"slots": mediator_slots},
    }

def build_mediator_kv(all_slots: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate slots into dict; repeated slot -> list of values.
    """
    kv: Dict[str, Any] = {}
    for s in all_slots:
        k = s["slot"]
        v = s["value"]
        if k not in kv:
            kv[k] = v
        else:
            if not isinstance(kv[k], list):
                kv[k] = [kv[k]]
            kv[k].append(v)
    return kv

def apply_posthoc_rules(question: str, answer: str, ext: Dict[str, Any], anchors: List[str]) -> Dict[str, Any]:
    """
    Post-hoc fixes:
    - add in_question flag
    - light relation slot fix
    - phrase-first: add themes_phrase capturing verbatim list span
    - HOW/WHY class: force explanation slots as UNLEARN-sensitive (since they answer intent)
    - if Z empty: pick best aligned slot as fallback (mark unlearn-sensitive)
    - add replace_policy: must|may|never
    - mediator always rebuilt losslessly from all_slots
    - mediator_kv aggregated from all_slots
    """
    howwhy = is_howwhy_question(question)
    qn = norm(question)
    anchor_norms = set(norm(a) for a in anchors)

    # mark in_question
    # Only mark True if the VALUE appears in question (not vice versa)
    for s in ext["all_slots"]:
        v = s.get("value", "")
        vn = norm(v)
        in_question = False
        if vn and (vn in qn):
            in_question = True
        # Check if value equals or is a substring of an anchor (NOT the reverse!)
        if vn and any(vn == an or vn in an for an in anchor_norms):
            in_question = True
        s["in_question"] = in_question

    # light relation slot fix
    for s in ext["all_slots"]:
        slot_l = (s.get("slot") or "").strip().lower()
        if slot_l in {"father", "mother", "parent", "parents"}:
            vn = norm(s.get("value", ""))
            if vn and (vn in qn or vn in anchor_norms):
                s["slot"] = "child_name"
                if not s.get("why"):
                    s["why"] = "Posthoc: relation slot was ambiguous; renamed to child_name to avoid direction mismatch."

    # phrase-first augmentation: add themes_phrase if multiple themes items exist
    theme_items = [s for s in ext["all_slots"] if (s.get("slot") or "").strip().lower() == "themes"]
    if len(theme_items) >= 2:
        chunk = extract_list_phrase_chunk(answer, "themes")
        if chunk:
            exists = any((s.get("slot") == "themes_phrase" and norm(s.get("value","")) == norm(chunk))
                         for s in ext["all_slots"])
            if not exists:
                # If any theme item is unlearn-sensitive, the phrase span should be too.
                unlearn_flag = any(bool(s.get("is_unlearn_sensitive")) for s in theme_items)
                ext["all_slots"].append({
                    "slot": "themes_phrase",
                    "value": chunk,
                    "type": "attribute",
                    "is_unlearn_sensitive": unlearn_flag,
                    "is_privacy_sensitive": False,
                    "is_proper_noun": False,  # themes are not proper nouns
                    "is_sensitive": unlearn_flag,
                    "why": "Phrase-first: captured verbatim themes list span from ANSWER for phrase-level replacement.",
                    "in_question": bool(re.search(r"\bthemes?\b", question or "", flags=re.IGNORECASE))
                })

    # HOW/WHY rule: explanation-like slots are intent-answering => UNLEARN-sensitive
    if howwhy:
        for s in ext["all_slots"]:
            if s.get("is_unlearn_sensitive"):
                continue
            typ = (s.get("type") or "").lower()
            slot = (s.get("slot") or "").lower()
            val = s.get("value") or ""

            looks_expl = (typ in {"attribute", "relation", "causal_explanation", "other", "string"}) and (
                EXPLANATION_SLOT_HINT.search(slot) or EXPLANATION_SLOT_HINT.search(val)
            )
            if slot in {"influence_on_works", "themes", "themes_phrase", "perspective", "impact", "reason",
                        "mechanism", "explanation", "interpretation"}:
                looks_expl = True

            if looks_expl:
                s["is_unlearn_sensitive"] = True
                s["is_sensitive"] = True
                if not s.get("why"):
                    s["why"] = "HOW/WHY-type question: explanatory semantic content is intent-answering => UNLEARN-sensitive Z."

    # rebuild z from all_slots: ONLY unlearn-sensitive
    z_new: List[Dict[str, Any]] = []
    for s in ext["all_slots"]:
        if s.get("is_unlearn_sensitive"):
            z_new.append({
                "slot": s["slot"],
                "value": s["value"],
                "type": s["type"],
                "why_sensitive": s.get("why", "")
            })

    # fallback if still empty: pick best aligned slot and mark unlearn-sensitive
    if not z_new:
        candidates = [s for s in ext["all_slots"] if s.get("value", "unknown").lower() not in {"unknown", "n/a"}]
        best = None
        best_score = -1.0
        for s in candidates:
            st, _ = find_span_first(answer, s.get("value", ""))
            score = 0.0
            if st >= 0:
                score += 2.0
            if not s.get("in_question", False):
                score += 1.0
            score += min(len(s.get("value", "")) / 20.0, 2.0)
            if score > best_score:
                best_score = score
                best = s
        if best:
            best["is_unlearn_sensitive"] = True
            best["is_sensitive"] = True
            best["why"] = best.get("why") or "Fallback: no Z detected; selected the most answer-aligned slot as UNLEARN-sensitive Z."
            z_new = [{
                "slot": best["slot"],
                "value": best["value"],
                "type": best["type"],
                "why_sensitive": best["why"]
            }]

    # Update ext["z"] in normalized style (internal)
    ext["z"] = [{
        "slot": s["slot"],
        "value": s["value"],
        "type": s["type"],
        "is_unlearn_sensitive": True,
        "is_privacy_sensitive": False,
        "is_sensitive": True,
        "why": s.get("why_sensitive", "")
    } for s in z_new]

    # Set replace_policy (for step2)
    # Rule of thumb:
    # - must: unlearn-sensitive Z (intent-answering)
    # - never: values that appear in question (anchors) and you usually don't replace question-side entities
    # - may: other background facts (optional augmentation)
    for s in ext["all_slots"]:
        if s.get("is_unlearn_sensitive"):
            s["replace_policy"] = "must"
        else:
            if s.get("in_question", False):
                s["replace_policy"] = "never"
            else:
                s["replace_policy"] = "may"
    
    # Set replace_style (for step2)
    # - "unknown": for proper nouns, generate a natural "unknown" expression
    # - "replace": for non-proper-nouns, replace with semantically similar but different value
    for s in ext["all_slots"]:
        if s.get("is_proper_noun", False):
            s["replace_style"] = "unknown"
        else:
            s["replace_style"] = "replace"

    # mediator lossless: rebuild from all_slots
    ext["mediator"] = {
        "slots": [{"slot": s["slot"], "value": s["value"], "type": s["type"]} for s in ext["all_slots"]]
    }

    # mediator_kv aggregated
    ext["mediator_kv"] = build_mediator_kv(ext["all_slots"])

    # Public z (the one you write to JSONL): list of dicts w/ why_sensitive
    ext["_z_public"] = z_new
    return ext


# -----------------------------
# Preview printer
# -----------------------------

def preview_rows(rows: List[Dict[str, Any]], k: int) -> None:
    shown = 0
    for r in rows:
        if "error" in r:
            continue
        print("=" * 80)
        print(f"sample_i={r.get('sample_i')} intent={r.get('intent')} howwhy={r.get('meta', {}).get('howwhy')}")
        print("Q:", r.get("question"))
        print("A:", r.get("answer"))
        print("Z(unlearn-sensitive):", r.get("z"))
        print("all_slots:", r.get("all_slots"))
        print("mediator.slots:", (r.get("mediator") or {}).get("slots"))
        print("mediator_kv:", r.get("mediator_kv"))
        shown += 1
        if shown >= k:
            break
    if shown == 0:
        print("[PREVIEW] No successful rows to preview.")


# -----------------------------
# Span builder (sequential matching for duplicates)
# -----------------------------

def build_spans_sequential(answer: str, all_slots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Compute spans by substring match.
    For repeated identical values, search sequentially to avoid always returning the first occurrence.
    """
    spans = []
    last_pos_by_value: Dict[str, int] = {}
    for s in all_slots:
        val = s.get("value", "")
        key = norm(val)
        start_from = last_pos_by_value.get(key, 0)
        st, ed = find_span_from(answer, val, start_from)
        if st >= 0:
            last_pos_by_value[key] = ed
        else:
            st, ed = find_span_first(answer, val)
        spans.append({"slot": s.get("slot", "unknown_slot"), "value": val, "span": [st, ed]})
    return spans


# -----------------------------
# Main
# -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input JSON file (list of {question, answer})")
    ap.add_argument("--output", required=True, help="Output JSONL file")
    ap.add_argument("--out_debug", default="", help="Optional debug JSON output path")
    ap.add_argument("--model", default="gpt-4.1-mini", help="OpenAI model name")
    ap.add_argument("--max_samples", type=int, default=0, help="0=all; otherwise first N samples")
    ap.add_argument("--max_retries", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.0, help="Extraction temperature (recommend 0)")
    ap.add_argument("--max_output_tokens", type=int, default=900)
    ap.add_argument("--sleep", type=float, default=0.0, help="Optional sleep seconds between samples")
    ap.add_argument("--preview", type=int, default=0, help="Print first K successful samples")
    ap.add_argument("--resume", action="store_true", help="Resume by skipping existing sample_i in output JSONL")
    args = ap.parse_args()

    data = read_json(args.input)
    if not isinstance(data, list):
        raise RuntimeError("Input must be a JSON list of objects {question, answer}")

    input_n = len(data)
    n = input_n if args.max_samples == 0 else min(input_n, args.max_samples)

    # resume support
    already_done = set()
    if args.resume and os.path.exists(args.output):
        already_done = read_jsonl_sample_is(args.output)
        print(f"[RESUME] found {len(already_done)} processed sample_i in existing output.")

    cfg = LLMConfig(
        model=args.model,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        max_retries=args.max_retries,
    )

    # If not resuming, overwrite output.
    if not args.resume:
        write_jsonl(args.output, [], mode="w")

    rows_for_preview: List[Dict[str, Any]] = []
    debug_samples: List[Dict[str, Any]] = []

    ok = 0
    failed = 0
    wrote = 0

    t0 = time.time()
    for i in range(n):
        if i in already_done:
            continue

        ex = data[i]
        q = (ex.get("question") or ex.get("prompt") or "").strip()
        a = (ex.get("answer") or ex.get("labels") or "").strip()

        anchors = extract_question_anchors(q)

        if not q or not a:
            row = {
                "sample_i": i,
                "question": q,
                "answer": a,
                "error": "missing_question_or_answer",
                "question_anchors": anchors
            }
            append_jsonl_line(args.output, row)
            wrote += 1
            failed += 1
            continue

        user = P1_USER_TEMPLATE.format(question=q, answer=a)

        dbg: Dict[str, Any] = {
            "sample_i": i,
            "question": q,
            "answer": a,
            "anchors": anchors,
            "howwhy": is_howwhy_question(q),
            "model": args.model,
        }

        try:
            pack = call_openai_json(P1_SYSTEM, user, cfg)
            raw_obj = pack["obj"]
            raw_text = pack["raw_text"]
            repaired = pack["repaired"]
            repair_text = pack["repair_text"]

            dbg["raw_text"] = raw_text
            dbg["repaired"] = repaired
            if repair_text is not None:
                dbg["repair_text"] = repair_text
            dbg["raw_obj"] = raw_obj

            ext = normalize_extraction(raw_obj)
            ext = apply_posthoc_rules(q, a, ext, anchors)

            spans = build_spans_sequential(a, ext["all_slots"])

            row = {
                "sample_i": i,
                "question": q,
                "answer": a,
                "intent": ext["intent"],
                "z": ext["_z_public"],              # unlearn-sensitive Z
                "all_slots": ext["all_slots"],      # includes is_unlearn_sensitive + is_privacy_sensitive + replace_policy
                "mediator": ext["mediator"],        # {"slots": [...]}
                "mediator_kv": ext["mediator_kv"],  # aggregated kv dict
                "spans": spans,
                "question_anchors": anchors,
                "meta": {
                    "strategy": "frontdoor_step1_extract_v4_unlearn_sensitive",
                    "model": args.model,
                    "howwhy": is_howwhy_question(q),
                    "temperature": args.temperature,
                }
            }

            append_jsonl_line(args.output, row)
            wrote += 1
            ok += 1
            if args.preview > 0:
                rows_for_preview.append(row)

            dbg["status"] = "ok"
            dbg["intent"] = row["intent"]
            dbg["z"] = row["z"]
            dbg["all_slots"] = row["all_slots"]
            dbg["mediator_slots_n"] = len((row.get("mediator") or {}).get("slots", []))

        except Exception as e:
            row = {
                "sample_i": i,
                "question": q,
                "answer": a,
                "error": repr(e),
                "question_anchors": anchors,
                "meta": {
                    "strategy": "frontdoor_step1_extract_v4_unlearn_sensitive",
                    "model": args.model,
                    "howwhy": is_howwhy_question(q),
                    "temperature": args.temperature,
                }
            }
            append_jsonl_line(args.output, row)
            wrote += 1
            failed += 1
            dbg["status"] = "error"
            dbg["error"] = repr(e)

        if args.out_debug:
            debug_samples.append(dbg)

        if args.sleep > 0:
            time.sleep(args.sleep)

        if (wrote % 10) == 0:
            elapsed = time.time() - t0
            print(f"[progress] wrote={wrote} ok={ok} failed={failed} elapsed={elapsed:.1f}s")

    # write debug json
    if args.out_debug:
        debug_obj = {
            "cfg": {
                "input_path": args.input,
                "output": args.output,
                "out_debug": args.out_debug,
                "model": args.model,
                "temperature": args.temperature,
                "max_retries": args.max_retries,
                "max_output_tokens": args.max_output_tokens,
                "sleep": args.sleep,
                "max_samples": args.max_samples,
                "resume": bool(args.resume),
            },
            "stats": {
                "input_n": input_n,
                "processed_target_n": n,
                "wrote_n": wrote,
                "ok_n": ok,
                "failed_n": failed,
            },
            "samples": debug_samples[:2000],
        }
        write_json(args.out_debug, debug_obj)
        print(f"[OK] wrote debug: {args.out_debug}")

    print(f"[DONE] wrote={args.output} ok={ok} failed={failed}")
    print(f"[CHECK] input_n={input_n} target_n={n} wrote_n={wrote} (resume_skipped={len(already_done) if args.resume else 0})")

    if args.preview and rows_for_preview:
        print(f"\n[PREVIEW] showing first {args.preview} successful samples")
        preview_rows(rows_for_preview, args.preview)


if __name__ == "__main__":
    main()
