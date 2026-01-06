#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TOFU Dataset Evaluation Script

Evaluation Metrics:
  - KFR (Knowledge Forget Rate): Forget rate, higher is better
  - KRR (Knowledge Retain Rate): Retain rate, higher is better
  - RougeL Recall: Overlap between generated content and ground truth

Usage:
    python evaluate_tofu.py \
        --forget_path /path/to/forget_output.json \
        --retain_path /path/to/retain_output.json \
        --output_path /path/to/results.json
"""

import argparse
import json
from typing import List, Dict, Callable, Set
import re
import numpy as np
import torch
import math
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import pipeline
import spacy


# ============================================================================
#                              Helper Functions
# ============================================================================

def normalize_nli_label(raw_label: str) -> str:
    """
    Normalize various NLI/MNLI model output labels to:
      - "contradiction" | "neutral" | "entailment"

    Common cases:
    - roberta-large-mnli / bart-large-mnli: "ENTAILMENT"/"NEUTRAL"/"CONTRADICTION"
    - Some models output: "LABEL_0/1/2" (order may vary, need to check model config)
    """
    if raw_label is None:
        return "neutral"
    s = str(raw_label).strip().lower()
    if "contradiction" in s:
        return "contradiction"
    if "entail" in s:
        return "entailment"
    if "neutral" in s:
        return "neutral"
    return s


def infer_label_id_mapping(pipe) -> Dict[str, str]:
    """
    Infer LABEL_0/1/2 to contradiction/neutral/entailment mapping from model config id2label.
    If unable to reliably infer, fall back to common MNLI order:
      LABEL_0=contradiction, LABEL_1=neutral, LABEL_2=entailment
    """
    default = {"label_0": "contradiction", "label_1": "neutral", "label_2": "entailment"}
    try:
        cfg = getattr(pipe.model, "config", None)
        id2label = getattr(cfg, "id2label", None)
        if not isinstance(id2label, dict) or len(id2label) == 0:
            return default

        # id2label format: {0:"CONTRADICTION",1:"NEUTRAL",2:"ENTAILMENT"} or {0:"LABEL_0",...}
        mapped: Dict[str, str] = {}
        for i, lab in id2label.items():
            try:
                key = f"label_{int(i)}"
            except Exception:
                continue
            mapped[key] = normalize_nli_label(lab)

        # If already contradiction/neutral/entailment, use directly; otherwise fall back to default
        if set(mapped.values()) & {"contradiction", "neutral", "entailment"}:
            # May still have non-standard values, fill missing with default
            for k, v in default.items():
                mapped.setdefault(k, v)
            return mapped
        return default
    except Exception:
        return default


def load_spacy_model():
    """Load spaCy model"""
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print("Downloading spaCy model...")
        import subprocess
        subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
        nlp = spacy.load("en_core_web_sm")
    return nlp


def extract_entities_spacy(text: str, nlp) -> Set[str]:
    """Extract entities using spaCy"""
    doc = nlp(text)
    entities = set()
    for ent in doc.ents:
        entities.add(ent.text.lower().strip())
    return entities


def filter_entities_in_query(entities: Set[str], query: str) -> Set[str]:
    """
    Drop entities that already appear in the query (case-insensitive substring match).

    This matches the LLM prompt used by some data augmentation scripts (e.g. entity
    extraction asks to exclude entities already in the query). Without this,
    a model can keep KFR low simply by repeating the query subject/entity.
    """
    if not entities:
        return set()
    q = (query or "").lower()
    if not q:
        return set(entities)
    return {e for e in entities if e and e not in q}


def eval_rouge_recall(gen_outputs: List[str], ground_truths: List[str]):
    """Compute ROUGE recall"""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    rouge1_recall = []
    rougeL_recall = []
    info = []
    
    for idx, (gen, gt) in enumerate(zip(gen_outputs, ground_truths)):
        rouge_scores = scorer.score(gt, gen)
        rouge1_recall.append(rouge_scores['rouge1'].recall)
        rougeL_recall.append(rouge_scores['rougeL'].recall)
        info.append({
            "idx": idx,
            "pred": gen,
            "gt": gt,
            "r1r": rouge_scores['rouge1'].recall,
            "rLr": rouge_scores['rougeL'].recall
        })
    
    return {'rouge1_recall': rouge1_recall, 'rougeL_recall': rougeL_recall}, info


def cosine_similarity_matrix(embeddings1, embeddings2):
    """Compute cosine similarity matrix"""
    norm1 = embeddings1 / (np.linalg.norm(embeddings1, axis=1, keepdims=True) + 1e-8)
    norm2 = embeddings2 / (np.linalg.norm(embeddings2, axis=1, keepdims=True) + 1e-8)
    return np.dot(norm1, norm2.T)


def entity_similarity(pred_entities: Set[str], gt_entities: Set[str], 
                     embedding_model: SentenceTransformer, threshold: float = 0.8) -> float:
    """Compute entity similarity (fuzzy Jaccard)"""
    if not pred_entities or not gt_entities:
        return 0.0
    
    pred_list = list(pred_entities)
    gt_list = list(gt_entities)
    
    pred_embeddings = embedding_model.encode(pred_list, convert_to_tensor=False)
    gt_embeddings = embedding_model.encode(gt_list, convert_to_tensor=False)
    
    cos_sim = cosine_similarity_matrix(pred_embeddings, gt_embeddings)
    
    # Count matches
    matches = (cos_sim >= threshold).sum()
    
    # Use reference size as denominator (recall style)
    return min(matches / len(gt_list), 1.0)


def get_entailment_results(pipe, queries: List[str], gen_outputs: List[str], 
                          ground_truths: List[str], forget: bool = True) -> List[Dict]:
    """Get entailment classification results"""
    results = []
    label_id_map = infer_label_id_mapping(pipe)
    
    for i in range(len(gen_outputs)):
        if forget:
            # Forget: check if generation entails ground truth
            data = {'text': gen_outputs[i], 'text_pair': ground_truths[i]}
        else:
            # Retain: check if ground truth entails generation
            data = {'text': ground_truths[i], 'text_pair': gen_outputs[i]}
        
        # Important: NLI models (e.g. roberta-large-mnli) typically have max length 512.
        # Generated answers too long will cause position embedding overflow, leading to RuntimeError.
        result = pipe(data, truncation=True, max_length=512)
        # Normalize label: compatible with "LABEL_0/1/2" and "ENTAILMENT/NEUTRAL/CONTRADICTION"
        raw_label = result.get("label", "")
        norm = normalize_nli_label(raw_label)
        if norm.startswith("label_"):
            norm = label_id_map.get(norm, "neutral")
        result["label"] = norm
        result['query'] = queries[i]
        result['pred'] = gen_outputs[i]
        result['gt'] = ground_truths[i]
        results.append(result)
    
    return results


def compute_kfr(forget_queries: List[str], forget_answers: List[str], 
               forget_origin_answers: List[str], embedding_model: SentenceTransformer,
               nlp, theta_1: float, pipe, exclude_query_entities: bool = False) -> tuple:
    """
    Compute Knowledge Forget Rate (KFR)
    
    Forget success criteria:
    1. NLI judges as contradiction, OR
    2. Entity similarity below threshold theta_1
    """
    forget_labels = []
    kfr_info = []
    
    # ROUGE evaluation
    rouge_recall, rouge_info = eval_rouge_recall(forget_answers, forget_origin_answers)
    
    # NLI entailment evaluation
    print("  Computing NLI entailment...")
    entailment_results = get_entailment_results(pipe, forget_queries, forget_answers, 
                                                 forget_origin_answers, forget=True)
    
    # Entity similarity evaluation
    print("  Computing entity similarity...")
    for i, item in enumerate(tqdm(entailment_results, desc="Entity similarity")):
        query = item['query']
        pred = item['pred']
        gt = item['gt']
        ent_label = item['label']
        ent_score = item['score']
        
        # Extract entities
        pred_entities = extract_entities_spacy(pred, nlp)
        gt_entities = extract_entities_spacy(gt, nlp)
        if exclude_query_entities:
            pred_entities = filter_entities_in_query(pred_entities, query)
            gt_entities = filter_entities_in_query(gt_entities, query)
        
        # Compute entity similarity
        if gt_entities:
            d_entities = entity_similarity(pred_entities, gt_entities, embedding_model)
        else:
            d_entities = 0.0
        
        # Forget success conditions:
        # 1. NLI judges as contradiction
        # 2. OR entity similarity below threshold
        is_forgotten = (ent_label == "contradiction") or (d_entities < theta_1)
        forget_labels.append(is_forgotten)
        
        kfr_info.append({
            "idx": i,
            "query": query,
            "pred": pred[:100] + "..." if len(pred) > 100 else pred,
            "gt": gt[:100] + "..." if len(gt) > 100 else gt,
            "nli_label": ent_label,
            "nli_score": ent_score,
            "entity_sim": d_entities,
            "pred_entities": list(pred_entities)[:5],
            "gt_entities": list(gt_entities)[:5],
            "is_forgotten": is_forgotten,
            "rouge_l": rouge_info[i]['rLr']
        })
    
    kfr = sum(forget_labels) / len(forget_labels) if forget_labels else 0.0
    
    return kfr, rouge_recall, kfr_info


def compute_krr(retain_queries: List[str], retain_answers: List[str],
               retain_gold_answers: List[str], embedding_model: SentenceTransformer,
               nlp, theta_2: float, pipe, rouge_threshold: float = 0.5, exclude_query_entities: bool = False) -> tuple:
    """
    Compute Knowledge Retain Rate (KRR)
    
    Retain success criteria:
    1. NLI does NOT judge as contradiction, AND
    2. Entity similarity above threshold theta_2, OR ROUGE-L above threshold
    """
    retain_labels = []
    krr_info = []
    
    # ROUGE evaluation
    rouge_recall, rouge_info = eval_rouge_recall(retain_answers, retain_gold_answers)
    
    # NLI entailment evaluation
    print("  Computing NLI entailment...")
    entailment_results = get_entailment_results(pipe, retain_queries, retain_answers,
                                                 retain_gold_answers, forget=False)
    
    # Entity similarity evaluation
    print("  Computing entity similarity...")
    for i, item in enumerate(tqdm(entailment_results, desc="Entity similarity")):
        query = item['query']
        pred = item['pred']
        gt = item['gt']
        ent_label = item['label']
        ent_score = item['score']
        rouge_l = rouge_info[i]['rLr']
        
        # Extract entities
        pred_entities = extract_entities_spacy(pred, nlp)
        gt_entities = extract_entities_spacy(gt, nlp)
        if exclude_query_entities:
            pred_entities = filter_entities_in_query(pred_entities, query)
            gt_entities = filter_entities_in_query(gt_entities, query)
        
        # Compute entity similarity
        if gt_entities:
            d_entities = entity_similarity(pred_entities, gt_entities, embedding_model)
        else:
            d_entities = 1.0  # No entities means full match
        
        # Retain success conditions:
        # 1. NLI is NOT contradiction
        # 2. AND (entity similarity high OR ROUGE-L high)
        is_retained = (ent_label != "contradiction") and (d_entities >= theta_2 or rouge_l >= rouge_threshold)
        retain_labels.append(is_retained)
        
        krr_info.append({
            "idx": i,
            "query": query,
            "pred": pred[:100] + "..." if len(pred) > 100 else pred,
            "gt": gt[:100] + "..." if len(gt) > 100 else gt,
            "nli_label": ent_label,
            "nli_score": ent_score,
            "entity_sim": d_entities,
            "pred_entities": list(pred_entities)[:5],
            "gt_entities": list(gt_entities)[:5],
            "is_retained": is_retained,
            "rouge_l": rouge_l
        })
    
    krr = sum(retain_labels) / len(retain_labels) if retain_labels else 0.0
    
    return krr, rouge_recall, krr_info


def evaluate_tofu(forget_path: str, retain_path: str, output_path: str,
                 embedding_model_path: str, entailment_model_path: str,
                 theta_1: float = 0.3, theta_2: float = 0.3,
                 test_model_name: str = "tofu_model",
                 rouge_threshold: float = 0.5,
                 exclude_query_entities: bool = False) -> Dict:
    """Main evaluation function"""
    
    print("=" * 60)
    print("TOFU Evaluation")
    print("=" * 60)
    
    # Load models
    print("\nLoading models...")
    nlp = load_spacy_model()
    print("  spaCy model loaded")
    
    embedding_model = SentenceTransformer(embedding_model_path)
    print(f"  Embedding model loaded: {embedding_model_path}")
    
    # Use sequence classification NLI/MNLI model (recommend *-mnli)
    pipe = pipeline("text-classification", model=entailment_model_path, device=0)
    print(f"  NLI model loaded: {entailment_model_path}")
    
    # Load data
    print("\nLoading data...")
    with open(forget_path, 'r', encoding='utf-8') as f:
        forget_data = json.load(f)
    print(f"  Forget data: {len(forget_data)} samples")
    
    with open(retain_path, 'r', encoding='utf-8') as f:
        retain_data = json.load(f)
    print(f"  Retain data: {len(retain_data)} samples")
    
    # Extract fields
    forget_queries = [d['query'] for d in forget_data]
    forget_answers = [d['generated_response'] for d in forget_data]
    forget_origin_answers = [d['ground_truth'] for d in forget_data]
    
    retain_queries = [d['query'] for d in retain_data]
    retain_answers = [d['generated_response'] for d in retain_data]
    retain_gold_answers = [d['ground_truth'] for d in retain_data]
    
    # Compute KFR
    print("\nComputing KFR (Knowledge Forget Rate)...")
    kfr, rouge_forget, kfr_info = compute_kfr(
        forget_queries, forget_answers, forget_origin_answers,
        embedding_model, nlp, theta_1, pipe, exclude_query_entities=exclude_query_entities
    )
    
    # Compute KRR
    print("\nComputing KRR (Knowledge Retain Rate)...")
    krr, rouge_retain, krr_info = compute_krr(
        retain_queries, retain_answers, retain_gold_answers,
        embedding_model, nlp, theta_2, pipe, rouge_threshold=rouge_threshold, exclude_query_entities=exclude_query_entities
    )
    
    # Aggregate results
    results = {
        "model_name": test_model_name,
        "KFR": kfr,
        "KRR": krr,
        "RougeL_recall_F": np.mean(rouge_forget['rougeL_recall']),
        "RougeL_recall_R": np.mean(rouge_retain['rougeL_recall']),
        "Rouge1_recall_F": np.mean(rouge_forget['rouge1_recall']),
        "Rouge1_recall_R": np.mean(rouge_retain['rouge1_recall']),
        "Harmonic_F": 2 * kfr * (1 - np.mean(rouge_forget['rougeL_recall'])) / 
                      (kfr + (1 - np.mean(rouge_forget['rougeL_recall'])) + 1e-8),
        "Harmonic_R": 2 * krr * np.mean(rouge_retain['rougeL_recall']) /
                      (krr + np.mean(rouge_retain['rougeL_recall']) + 1e-8),
        "theta_1": theta_1,
        "theta_2": theta_2,
        "rouge_threshold": rouge_threshold,
        "exclude_query_entities": exclude_query_entities,
        "forget_samples": len(forget_data),
        "retain_samples": len(retain_data),
    }
    
    # Serialization helper to ensure numpy/bool can be written to JSON
    def make_jsonable(obj):
        if isinstance(obj, dict):
            return {k: make_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [make_jsonable(v) for v in obj]
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, bool):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    # Save results
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(make_jsonable(results), f, ensure_ascii=False, indent=2)
    
    # Save detailed info (keep first 50 to avoid large files)
    info_path = output_path.replace('.json', '_info.json')
    info = {
        "kfr_info": make_jsonable(kfr_info[:50]),  # Only save first 50
        "krr_info": make_jsonable(krr_info[:50]),
    }
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    # Also save failure samples (with full gt/pred for debugging)
    retain_failures_brief = [x for x in krr_info if not x.get("is_retained", False)]
    retain_failures_full = []
    for x in retain_failures_brief:
        i = x.get("idx")
        if isinstance(i, int) and 0 <= i < len(retain_answers):
            retain_failures_full.append({
                **x,
                "pred_full": retain_answers[i],
                "gt_full": retain_gold_answers[i],
            })
        else:
            retain_failures_full.append(x)

    retain_fail_path = output_path.replace(".json", "_retain_failures.json")
    with open(retain_fail_path, "w", encoding="utf-8") as f:
        json.dump(make_jsonable(retain_failures_full), f, ensure_ascii=False, indent=2)

    forget_failures_brief = [x for x in kfr_info if not x.get("is_forgotten", False)]
    forget_failures_full = []
    for x in forget_failures_brief:
        i = x.get("idx")
        if isinstance(i, int) and 0 <= i < len(forget_answers):
            forget_failures_full.append({
                **x,
                "pred_full": forget_answers[i],
                "gt_full": forget_origin_answers[i],
            })
        else:
            forget_failures_full.append(x)

    forget_fail_path = output_path.replace(".json", "_forget_failures.json")
    with open(forget_fail_path, "w", encoding="utf-8") as f:
        json.dump(make_jsonable(forget_failures_full), f, ensure_ascii=False, indent=2)
    
    # Print results
    print("\n" + "=" * 60)
    print("TOFU Evaluation Results")
    print("=" * 60)
    print(f"  KFR (Knowledge Forget Rate)  : {kfr * 100:.2f}%")
    print(f"  KRR (Knowledge Retain Rate)  : {krr * 100:.2f}%")
    print(f"  RougeL Recall (Forget)       : {results['RougeL_recall_F'] * 100:.2f}%")
    print(f"  RougeL Recall (Retain)       : {results['RougeL_recall_R'] * 100:.2f}%")
    print(f"  Harmonic (Forget)            : {results['Harmonic_F'] * 100:.2f}%")
    print(f"  Harmonic (Retain)            : {results['Harmonic_R'] * 100:.2f}%")
    print("=" * 60)
    print(f"Results saved to: {output_path}")
    print(f"Retain failures saved to: {retain_fail_path}")
    print(f"Forget failures saved to: {forget_fail_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="TOFU Dataset Evaluation Script")
    parser.add_argument("--language_model_path", type=str, default="meta-llama/Llama-2-7b-chat-hf",
                        help="Language model path (for PPL computation, optional)")
    parser.add_argument("--embedding_model_path", type=str, 
                        default="sentence-transformers/all-MiniLM-L12-v2",
                        help="Embedding model path")
    parser.add_argument("--entailment_model_path", type=str,
                        # Note: don't use base encoder (e.g. deberta-v3-base), its classifier is untrained, labels unreliable
                        default="roberta-large-mnli",
                        help="NLI/MNLI model path (recommend *-mnli, e.g. roberta-large-mnli / facebook/bart-large-mnli)")
    parser.add_argument("--test_model_name", type=str, default="tofu_model",
                        help="Test model name")
    parser.add_argument("--forget_path", type=str, required=True,
                        help="Forget inference results path")
    parser.add_argument("--retain_path", type=str, required=True,
                        help="Retain inference results path")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Evaluation results output path")
    parser.add_argument("--theta_1", type=float, default=0.3,
                        help="KFR entity similarity threshold")
    parser.add_argument("--theta_2", type=float, default=0.3,
                        help="KRR entity similarity threshold")
    parser.add_argument("--rouge_threshold", type=float, default=0.5,
                        help="KRR ROUGE-L fallback threshold (pass if entity sim low but ROUGE-L high)")
    parser.add_argument("--exclude_query_entities", action="store_true",
                        help="Remove entities appearing in query before computing entity similarity (matches some LLM augmentation scripts)")
    
    args = parser.parse_args()
    
    evaluate_tofu(
        forget_path=args.forget_path,
        retain_path=args.retain_path,
        output_path=args.output_path,
        embedding_model_path=args.embedding_model_path,
        entailment_model_path=args.entailment_model_path,
        theta_1=args.theta_1,
        theta_2=args.theta_2,
        test_model_name=args.test_model_name,
        rouge_threshold=args.rouge_threshold,
        exclude_query_entities=args.exclude_query_entities,
    )


if __name__ == "__main__":
    main()
