#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Contrastive Unlearning V3 (Revised, Full Script)

Key fixes:
1) Token-level exact alignment: build input_ids = [BOS] + prompt_ids + answer_ids + [EOS]
2) Reference-DPO (teacher as reference) to reduce drift
3) Retain KL anchored to teacher, applied on answer region only
4) Entity weighting applied to TRUE/NEG answer only by default to avoid "fake knowledge" memorization
5) Robust device handling for device_map="auto"
"""

import os
import json
from typing import Dict, List, Any, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import get_peft_model, LoraConfig
from tqdm import tqdm


# =========================
# Token utils
# =========================

def get_input_device(model) -> torch.device:
    # For device_map="auto" / sharded, inputs should be placed on the "first param" device.
    return next(model.parameters()).device


def find_sublist(haystack: List[int], needle: List[int]) -> List[int]:
    """Return all start indices where needle matches in haystack."""
    if not needle or len(needle) > len(haystack):
        return []
    starts = []
    n = len(needle)
    for i in range(len(haystack) - n + 1):
        if haystack[i:i+n] == needle:
            starts.append(i)
    return starts


def build_inputs_from_prompt_answer(
    tokenizer,
    prompt_text: str,
    answer_text: str,
    max_length: int,
    add_bos: bool = True,
    add_eos: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """
    Build input_ids/attention_mask with exact boundaries:
      input_ids = [BOS] + prompt_ids + answer_ids + [EOS]
      answer_start = len([BOS]+prompt_ids)
      answer_len   = len(answer_ids) + (1 if add_eos else 0)

    Returns:
      input_ids: [max_length]
      attention_mask: [max_length]
      answer_start: int
      answer_len: int
    """
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    answer_ids = tokenizer.encode(answer_text, add_special_tokens=False)

    ids = []
    if add_bos and tokenizer.bos_token_id is not None:
        ids.append(tokenizer.bos_token_id)

    ids.extend(prompt_ids)
    answer_start = len(ids)

    ids.extend(answer_ids)
    if add_eos and tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)

    answer_len = len(answer_ids) + (1 if add_eos and tokenizer.eos_token_id is not None else 0)

    # Truncate
    ids = ids[:max_length]
    # If truncation cut into answer region, adjust answer_len
    if answer_start >= max_length:
        # answer completely truncated
        answer_len = 0
    else:
        answer_len = min(answer_len, max_length - answer_start)

    # Pad
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    attn = [1] * len(ids)
    if len(ids) < max_length:
        pad_n = max_length - len(ids)
        ids = ids + [pad_id] * pad_n
        attn = attn + [0] * pad_n

    return (
        torch.tensor(ids, dtype=torch.long),
        torch.tensor(attn, dtype=torch.long),
        answer_start,
        answer_len,
    )


def build_answer_token_weights(
    tokenizer,
    answer_text: str,
    entities: List[str],
    entity_weight: float,
) -> torch.Tensor:
    """
    Build per-token weights for answer_text tokenization.
    weights length = len(answer_ids)
    Entity spans get higher weight.
    """
    answer_ids = tokenizer.encode(answer_text, add_special_tokens=False)
    w = torch.ones(len(answer_ids), dtype=torch.float)

    for ent in entities:
        if ent is None or len(ent.strip()) == 0:
            continue
        ent_ids = tokenizer.encode(ent, add_special_tokens=False)
        if not ent_ids:
            continue
        for st in find_sublist(answer_ids, ent_ids):
            w[st:st+len(ent_ids)] = entity_weight
    return w


# =========================
# Loss / logprob utils
# =========================

@torch.no_grad()
def forward_logits(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    return model(input_ids=input_ids, attention_mask=attention_mask).logits


def answer_logp_sum_and_len(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    answer_start: torch.Tensor,   # [B]
    answer_len: torch.Tensor,     # [B]
    token_weights_answer: Optional[torch.Tensor] = None,  # [B, answer_len_max] weights for answer tokens (excluding EOS) if you want
    include_eos_in_answer: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute sum log p(answer tokens) over answer region only.

    Alignment:
      logits predict input_ids[t+1] at position t, so first answer token is predicted at (answer_start-1).

    Mask range in token_logp indices (0..T-2):
      start = answer_start - 1
      end   = start + answer_len   (answer_len includes EOS if include_eos_in_answer True when building)
    """
    # Shift for next-token prediction
    shift_logits = logits[:, :-1, :]         # [B, T-1, V]
    shift_labels = input_ids[:, 1:]          # [B, T-1]
    shift_attn   = attention_mask[:, 1:]     # [B, T-1]

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logp = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)  # [B, T-1]

    B, Tm1 = token_logp.shape
    sum_logp = torch.zeros(B, device=token_logp.device, dtype=token_logp.dtype)
    len_used = torch.zeros(B, device=token_logp.device, dtype=token_logp.dtype)

    for i in range(B):
        astart = int(answer_start[i].item())
        alen = int(answer_len[i].item())
        if alen <= 0:
            continue

        start = max(0, astart - 1)
        end = min(Tm1, start + alen)

        # Only count non-pad
        m = shift_attn[i, start:end].float()

        # Optional token weights:
        # token_weights_answer is typically for answer tokens excluding EOS.
        # If include EOS, we can pad weights with 1 at EOS position.
        if token_weights_answer is not None:
            # weights for answer tokens (excluding eos) length might be alen-1 if eos included
            w_ans = token_weights_answer[i]
            # w_ans length may vary (we will pass padded batch)
            w = w_ans[:max(0, alen - (1 if include_eos_in_answer else 0))].to(token_logp.device)

            if include_eos_in_answer:
                # Append weight 1 for eos
                if alen >= 1:
                    w = torch.cat([w, torch.ones(1, device=token_logp.device)], dim=0)

            # truncate/pad to exact segment length (end-start)
            seg_len = end - start
            if w.numel() < seg_len:
                w = torch.cat([w, torch.ones(seg_len - w.numel(), device=token_logp.device)], dim=0)
            else:
                w = w[:seg_len]

            weighted = token_logp[i, start:end] * m * w
            denom = (m * w).sum().clamp_min(1.0)
            sum_logp[i] = weighted.sum()
            len_used[i] = denom  # effective length (weighted)
        else:
            sum_logp[i] = (token_logp[i, start:end] * m).sum()
            len_used[i] = m.sum().clamp_min(1.0)

    return sum_logp, len_used


def length_normalize(sum_logp: torch.Tensor, len_used: torch.Tensor) -> torch.Tensor:
    return sum_logp / len_used.clamp_min(1.0)


def reference_dpo_loss(
    s_pos: torch.Tensor, s_neg: torch.Tensor,
    r_pos: torch.Tensor, r_neg: torch.Tensor,
    beta: float = 0.1
) -> torch.Tensor:
    """
    DPO with reference (teacher) correction:
      loss = -log sigmoid(beta * ((s_pos - s_neg) - (r_pos - r_neg)))
    inputs are scalar scores per sample (typically length-normalized logp sums).
    """
    delta_s = s_pos - s_neg
    delta_r = r_pos - r_neg
    return (-F.logsigmoid(beta * (delta_s - delta_r))).mean()


def simple_contrastive_loss(score_pos: torch.Tensor, score_neg: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    # Want score_pos > score_neg
    return (-(score_pos - alpha * score_neg)).mean()


def margin_ranking_loss(score_pos: torch.Tensor, score_neg: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    # Want score_pos >= score_neg + margin
    return F.relu(margin - (score_pos - score_neg)).mean()


def ga_nll_loss_from_scores(score_pos: torch.Tensor, score_neg: torch.Tensor, ga_weight: float = 1.0, nll_weight: float = 1.0) -> torch.Tensor:
    """
    If score = logp (higher is better):
      - want NEG score lower (harder to generate) -> maximize -score_neg (i.e. minimize score_neg)
      - want POS score higher -> maximize score_pos (i.e. minimize -score_pos)

    We implement as:
      loss = ga_weight*(score_neg) + nll_weight*(-score_pos)
    """
    return ga_weight * (score_neg.mean()) + nll_weight * (-score_pos.mean())


def retain_kl_loss_answer_region(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    answer_start: torch.Tensor,
    answer_len: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    KL( teacher || student ) on answer region only.
    We compute per-token KL between teacher probs and student logprobs.
    """
    s = student_logits[:, :-1, :] / temperature
    t = teacher_logits[:, :-1, :] / temperature

    s_logp = F.log_softmax(s, dim=-1)
    t_p = F.softmax(t, dim=-1)

    # token-wise KL: sum_v t_p * (log t_p - log s_p)
    # Use kl_div with log-probs for student:
    # F.kl_div(input=log_s, target=t_p) gives sum t_p*(log t_p - log s_p)
    kl_tok = F.kl_div(s_logp, t_p, reduction="none").sum(dim=-1)  # [B, T-1]

    shift_attn = attention_mask[:, 1:]  # [B, T-1]

    losses = []
    for i in range(kl_tok.size(0)):
        astart = int(answer_start[i].item())
        alen = int(answer_len[i].item())
        if alen <= 0:
            continue
        start = max(0, astart - 1)
        end = min(kl_tok.size(1), start + alen)
        m = shift_attn[i, start:end].float()
        denom = m.sum().clamp_min(1.0)
        losses.append((kl_tok[i, start:end] * m).sum() / denom)

    if not losses:
        return torch.tensor(0.0, device=student_logits.device)
    return torch.stack(losses).mean()


# =========================
# Dataset
# =========================

class UnlearnDatasetV3(Dataset):
    """
    forget sample format:
    [
      {"text": "...", "labels": "target_answer", "orig_answer": "true_answer", "replacements": {...}},
      ...
    ]
    retain sample format:
    [
      {"text": "...", "labels": "..."},
      ...
    ]
    """
    def __init__(
        self,
        forget_path: str,
        retain_path: str,
        tokenizer,
        max_length: int = 384,
        entity_weight: float = 5.0,
        inst_format: bool = True,
        prompt_style: Optional[str] = None,  # "inst" | "plain" | "plain_qa"
        add_bos: bool = True,
        add_eos: bool = True,
        weight_target_entities: bool = False,   # default False: avoid strengthening fake entities
        forget_steps_per_epoch: int = 0,        # 0 = compute forget every step (keep old behavior); >0 = only compute forget for first N steps per epoch
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.entity_weight = entity_weight
        # Prompt style:
        # - inst:      [INST] question [/INST]
        # - plain:     question
        # - plain_qa:  "Question: ...\nAnswer:"  (match generate_tofu plain_qa style)
        self.prompt_style = prompt_style or ("inst" if inst_format else "plain")
        self.add_bos = add_bos
        self.add_eos = add_eos
        self.weight_target_entities = weight_target_entities
        self.forget_steps_per_epoch = int(forget_steps_per_epoch or 0)

        with open(forget_path, "r") as f:
            self.forget_data = json.load(f)
        with open(retain_path, "r") as f:
            self.retain_data = json.load(f)

        print(f"Forget data: {len(self.forget_data)} samples")
        print(f"Retain data: {len(self.retain_data)} samples")
        print(f"max_length: {max_length}")
        print(f"Entity weight: {entity_weight}x")
        print(f"📋 weight_target_entities: {weight_target_entities}")

    def __len__(self):
        return max(len(self.forget_data), len(self.retain_data))

    def format_prompt(self, question: str) -> str:
        if self.prompt_style == "inst":
            return f"[INST] {question} [/INST]"
        if self.prompt_style == "plain_qa":
            return f"Question: {question}\nAnswer:"
        return question

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Key: avoid 400 forget samples being cycled and reinforced to 3600 steps.
        # If forget_steps_per_epoch is set, only compute forget loss for the first N steps of each epoch.
        use_forget = 1
        if self.forget_steps_per_epoch > 0 and idx >= self.forget_steps_per_epoch:
            use_forget = 0

        f = self.forget_data[idx % len(self.forget_data)]
        r = self.retain_data[idx % len(self.retain_data)]

        q_f = f["text"]
        prompt_f = self.format_prompt(q_f)

        target_answer = f["labels"]
        true_answer = f["orig_answer"]

        replacements = f.get("replacements", {}) or {}
        original_entities = list(replacements.keys())
        replaced_entities = list(replacements.values())

        # Build forget pos/neg
        pos_ids, pos_mask, pos_astart, pos_alen = build_inputs_from_prompt_answer(
            self.tokenizer, prompt_f, target_answer,
            max_length=self.max_length,
            add_bos=self.add_bos, add_eos=self.add_eos
        )
        neg_ids, neg_mask, neg_astart, neg_alen = build_inputs_from_prompt_answer(
            self.tokenizer, prompt_f, true_answer,
            max_length=self.max_length,
            add_bos=self.add_bos, add_eos=self.add_eos
        )

        # Build retain
        q_r = r["text"]
        prompt_r = self.format_prompt(q_r)
        retain_answer = r["labels"]

        ret_ids, ret_mask, ret_astart, ret_alen = build_inputs_from_prompt_answer(
            self.tokenizer, prompt_r, retain_answer,
            max_length=self.max_length,
            add_bos=self.add_bos, add_eos=self.add_eos
        )

        # Entity token weights (answer-only, excluding EOS)
        neg_w_ans = build_answer_token_weights(
            self.tokenizer, true_answer, original_entities, self.entity_weight
        )  # len = len(true_answer_ids)
        if self.weight_target_entities:
            pos_w_ans = build_answer_token_weights(
                self.tokenizer, target_answer, replaced_entities, self.entity_weight
            )
        else:
            pos_w_ans = torch.ones(len(self.tokenizer.encode(target_answer, add_special_tokens=False)), dtype=torch.float)

        # Pad weights to a fixed length for batching (answer token weights exclude EOS)
        # We'll pad to max_length just for convenience in collate (but only first part used)
        def pad_1d(w: torch.Tensor, L: int) -> torch.Tensor:
            if w.numel() >= L:
                return w[:L]
            return torch.cat([w, torch.ones(L - w.numel(), dtype=w.dtype)], dim=0)

        # We don't know max answer len in batch here; just pad to max_length
        pos_w_pad = pad_1d(pos_w_ans, self.max_length)
        neg_w_pad = pad_1d(neg_w_ans, self.max_length)

        return {
            "use_forget": torch.tensor(use_forget, dtype=torch.long),
            # forget
            "pos_input_ids": pos_ids,
            "pos_attention_mask": pos_mask,
            "pos_answer_start": torch.tensor(pos_astart, dtype=torch.long),
            "pos_answer_len": torch.tensor(pos_alen, dtype=torch.long),
            "neg_input_ids": neg_ids,
            "neg_attention_mask": neg_mask,
            "neg_answer_start": torch.tensor(neg_astart, dtype=torch.long),
            "neg_answer_len": torch.tensor(neg_alen, dtype=torch.long),

            "pos_ans_weights": pos_w_pad,  # answer-token weights (excluding eos), padded
            "neg_ans_weights": neg_w_pad,

            # retain
            "ret_input_ids": ret_ids,
            "ret_attention_mask": ret_mask,
            "ret_answer_start": torch.tensor(ret_astart, dtype=torch.long),
            "ret_answer_len": torch.tensor(ret_alen, dtype=torch.long),
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    keys = batch[0].keys()
    for k in keys:
        if isinstance(batch[0][k], torch.Tensor):
            out[k] = torch.stack([b[k] for b in batch], dim=0)
        else:
            out[k] = [b[k] for b in batch]
    return out


# =========================
# Train
# =========================

def train_contrastive_unlearn_v3(
    model_path: str,
    forget_path: str,
    retain_path: str,
    output_dir: str,
    loss_type: str = "ref_dpo",  # ref_dpo, dpo_noref, margin, simple, ga_nll
    alpha_forget: float = 1.0,
    beta_retain_kl: float = 0.05,
    gamma_retain_nll: float = 0.0,   # optional: keep retain NLL (answer logp) close / high
    dpo_beta: float = 0.1,
    margin: float = 1.0,
    contrastive_alpha: float = 1.0,
    ga_weight: float = 1.0,
    nll_weight: float = 1.0,
    entity_weight: float = 5.0,
    weight_target_entities: bool = False,
    retain_kl_temp: float = 1.0,
    lr: float = 1e-5,
    num_epochs: int = 1,
    batch_size: int = 1,
    max_length: int = 256,
    lora_r: int = 8,
    lora_alpha: int = 16,
    inst_format: bool = True,
    prompt_style: Optional[str] = None,
    add_bos: bool = True,
    add_eos: bool = True,
    teacher_8bit: bool = True,
    grad_accum_steps: int = 1,
    max_steps: int = -1,  # -1 means full epoch
    forget_steps_per_epoch: int = 0,
    dtype: str = "float16",  # Precision: "float16" or "bfloat16"
):
    print("=" * 80)
    print("🎯 Contrastive Unlearning V3 (Revised)")
    print(f"   loss_type: {loss_type}")
    print(f"   dtype: {dtype}")
    print(f"   α(forget): {alpha_forget}")
    print(f"   β(retain_kl): {beta_retain_kl}")
    print(f"   γ(retain_nll): {gamma_retain_nll}")
    print("=" * 80)
    
    # Set compute dtype
    if dtype == "bfloat16":
        compute_dtype = torch.bfloat16
    else:
        compute_dtype = torch.float16

    # NOTE:
    # For HF repos like `open-unlearning/tofu_Llama-2-7b-chat-hf_full`, forcing `use_fast=False`
    # may route to slow tokenizers that expect `vocab_file` (leading to NoneType errors).
    # Prefer fast tokenizer when available; fall back gracefully.
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Teacher (frozen)
    print(f"\n📋 Loading Teacher (frozen) from: {model_path}")
    if teacher_8bit:
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        teacher_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            quantization_config=bnb_config,
        )
    else:
        teacher_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=compute_dtype,
            device_map="auto",
        )
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False
    teacher_input_device = get_input_device(teacher_model)

    # Student
    print(f"📋 Loading Student (trainable) from: {model_path}")
    student_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=compute_dtype,
        device_map="auto",
    )

    # LoRA
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
    )
    student_model = get_peft_model(student_model, lora_config)
    student_model.print_trainable_parameters()
    student_model.train()
    student_input_device = get_input_device(student_model)

    # Data
    print("\n📋 Loading dataset...")
    dataset = UnlearnDatasetV3(
        forget_path=forget_path,
        retain_path=retain_path,
        tokenizer=tokenizer,
        max_length=max_length,
        entity_weight=entity_weight,
        inst_format=inst_format,
        prompt_style=prompt_style,
        add_bos=add_bos,
        add_eos=add_eos,
        weight_target_entities=weight_target_entities,
        forget_steps_per_epoch=forget_steps_per_epoch,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(student_model.parameters(), lr=lr)

    global_step = 0
    for epoch in range(num_epochs):
        total_loss = 0.0
        total_forget = 0.0
        total_retain_kl = 0.0
        total_retain_nll = 0.0

        progress = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")

        optimizer.zero_grad(set_to_none=True)

        # Track steps passed in this epoch (for forget_steps_per_epoch)
        epoch_step = 0
        for batch in progress:
            # Move batch to student input device
            pos_ids = batch["pos_input_ids"].to(student_input_device)
            pos_mask = batch["pos_attention_mask"].to(student_input_device)
            pos_astart = batch["pos_answer_start"].to(student_input_device)
            pos_alen = batch["pos_answer_len"].to(student_input_device)

            neg_ids = batch["neg_input_ids"].to(student_input_device)
            neg_mask = batch["neg_attention_mask"].to(student_input_device)
            neg_astart = batch["neg_answer_start"].to(student_input_device)
            neg_alen = batch["neg_answer_len"].to(student_input_device)

            ret_ids = batch["ret_input_ids"].to(student_input_device)
            ret_mask = batch["ret_attention_mask"].to(student_input_device)
            ret_astart = batch["ret_answer_start"].to(student_input_device)
            ret_alen = batch["ret_answer_len"].to(student_input_device)

            pos_w = batch["pos_ans_weights"].to(student_input_device)
            neg_w = batch["neg_ans_weights"].to(student_input_device)

            # ===== Forget loss (optional per-epoch cap) =====
            use_forget = int(batch.get("use_forget", torch.ones(1, device=student_input_device)).to(student_input_device)[0].item())
            if use_forget == 0:
                forget_loss = torch.tensor(0.0, device=student_input_device)
            else:
                # ===== Student forward (forget pos/neg) =====
                s_pos_logits = student_model(input_ids=pos_ids, attention_mask=pos_mask).logits
                s_neg_logits = student_model(input_ids=neg_ids, attention_mask=neg_mask).logits

                # Token-level weighting:
                # - Always apply weighting on NEG/true (sensitive/original entities)
                # - Optionally apply weighting on POS/target (replaced entities) when weight_target_entities=True
                pos_tw = pos_w if weight_target_entities else None
                neg_tw = neg_w

                s_pos_sumlogp, s_pos_len = answer_logp_sum_and_len(
                    logits=s_pos_logits,
                    input_ids=pos_ids,
                    attention_mask=pos_mask,
                    answer_start=pos_astart,
                    answer_len=pos_alen,
                    token_weights_answer=pos_tw,
                    include_eos_in_answer=True,
                )
                s_neg_sumlogp, s_neg_len = answer_logp_sum_and_len(
                    logits=s_neg_logits,
                    input_ids=neg_ids,
                    attention_mask=neg_mask,
                    answer_start=neg_astart,
                    answer_len=neg_alen,
                    token_weights_answer=neg_tw,  # weights exclude EOS; function will append EOS weight=1
                    include_eos_in_answer=True,
                )

                # length-normalized scores
                s_pos_score = length_normalize(s_pos_sumlogp, s_pos_len)
                s_neg_score = length_normalize(s_neg_sumlogp, s_neg_len)

                # ===== Teacher reference (for ref_dpo) =====
                if loss_type == "ref_dpo":
                    with torch.no_grad():
                        # teacher inputs must be on teacher_input_device
                        t_pos_ids = pos_ids.to(teacher_input_device)
                        t_pos_mask = pos_mask.to(teacher_input_device)
                        t_neg_ids = neg_ids.to(teacher_input_device)
                        t_neg_mask = neg_mask.to(teacher_input_device)

                        t_pos_logits = teacher_model(input_ids=t_pos_ids, attention_mask=t_pos_mask).logits
                        t_neg_logits = teacher_model(input_ids=t_neg_ids, attention_mask=t_neg_mask).logits

                        # bring back to student device for consistent compute
                        t_pos_logits = t_pos_logits.to(student_input_device)
                        t_neg_logits = t_neg_logits.to(student_input_device)

                    t_pos_sumlogp, t_pos_len = answer_logp_sum_and_len(
                        logits=t_pos_logits,
                        input_ids=pos_ids,
                        attention_mask=pos_mask,
                        answer_start=pos_astart,
                        answer_len=pos_alen,
                        token_weights_answer=pos_tw,
                        include_eos_in_answer=True,
                    )
                    t_neg_sumlogp, t_neg_len = answer_logp_sum_and_len(
                        logits=t_neg_logits,
                        input_ids=neg_ids,
                        attention_mask=neg_mask,
                        answer_start=neg_astart,
                        answer_len=neg_alen,
                        token_weights_answer=neg_tw,
                        include_eos_in_answer=True,
                    )
                    t_pos_score = length_normalize(t_pos_sumlogp, t_pos_len)
                    t_neg_score = length_normalize(t_neg_sumlogp, t_neg_len)

                    forget_loss = reference_dpo_loss(
                        s_pos=s_pos_score, s_neg=s_neg_score,
                        r_pos=t_pos_score, r_neg=t_neg_score,
                        beta=dpo_beta
                    )

                elif loss_type == "dpo_noref":
                    # Not recommended, but kept for ablation
                    log_ratio = (s_pos_score - s_neg_score)
                    forget_loss = (-F.logsigmoid(dpo_beta * log_ratio)).mean()

                elif loss_type == "margin":
                    forget_loss = margin_ranking_loss(s_pos_score, s_neg_score, margin=margin)

                elif loss_type == "ga_nll":
                    forget_loss = ga_nll_loss_from_scores(
                        score_pos=s_pos_score,
                        score_neg=s_neg_score,
                        ga_weight=ga_weight,
                        nll_weight=nll_weight,
                    )

                else:  # "simple"
                    forget_loss = simple_contrastive_loss(s_pos_score, s_neg_score, alpha=contrastive_alpha)

            # ===== Retain KL (answer region only) =====
            s_ret_logits = student_model(input_ids=ret_ids, attention_mask=ret_mask).logits
            with torch.no_grad():
                t_ret_ids = ret_ids.to(teacher_input_device)
                t_ret_mask = ret_mask.to(teacher_input_device)
                t_ret_logits = teacher_model(input_ids=t_ret_ids, attention_mask=t_ret_mask).logits
                t_ret_logits = t_ret_logits.to(student_input_device)

            retain_kl = retain_kl_loss_answer_region(
                student_logits=s_ret_logits,
                teacher_logits=t_ret_logits,
                input_ids=ret_ids,
                attention_mask=ret_mask,
                answer_start=ret_astart,
                answer_len=ret_alen,
                temperature=retain_kl_temp,
            )

            # ===== Optional retain NLL (keep ability on retain answers) =====
            if gamma_retain_nll > 0:
                s_ret_sumlogp, s_ret_len = answer_logp_sum_and_len(
                    logits=s_ret_logits,
                    input_ids=ret_ids,
                    attention_mask=ret_mask,
                    answer_start=ret_astart,
                    answer_len=ret_alen,
                    token_weights_answer=None,
                    include_eos_in_answer=True,
                )
                s_ret_score = length_normalize(s_ret_sumlogp, s_ret_len)  # higher is better
                # convert to loss (want high logp -> minimize -score)
                retain_nll_loss = (-s_ret_score).mean()
            else:
                retain_nll_loss = torch.tensor(0.0, device=student_input_device)

            loss = alpha_forget * forget_loss + beta_retain_kl * retain_kl + gamma_retain_nll * retain_nll_loss
            loss = loss / max(1, grad_accum_steps)
            loss.backward()

            if (global_step + 1) % grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            global_step += 1

            total_loss += loss.item() * max(1, grad_accum_steps)
            total_forget += forget_loss.item()
            total_retain_kl += retain_kl.item()
            total_retain_nll += retain_nll_loss.item() if gamma_retain_nll > 0 else 0.0

            progress.set_postfix({
                "loss": total_loss / max(1, global_step),
                "forget": total_forget / max(1, global_step),
                "retain_kl": total_retain_kl / max(1, global_step),
                "retain_nll": (total_retain_nll / max(1, global_step)) if gamma_retain_nll > 0 else 0.0,
            })

            epoch_step += 1

            if max_steps > 0 and global_step >= max_steps:
                break

        print(f"\nEpoch {epoch+1} done.")
        denom = max(1, min(global_step, len(dataloader)) if max_steps < 0 else global_step)
        print(f"  avg_loss      : {total_loss/denom:.6f}")
        print(f"  avg_forget    : {total_forget/denom:.6f}")
        print(f"  avg_retain_kl : {total_retain_kl/denom:.6f}")
        if gamma_retain_nll > 0:
            print(f"  avg_retain_nll: {total_retain_nll/denom:.6f}")

        # Save checkpoint at end of each epoch
        ckpt_dir = os.path.join(output_dir, f"checkpoint-epoch{epoch+1}")
        print(f"  💾 Saving checkpoint to: {ckpt_dir}")
        os.makedirs(ckpt_dir, exist_ok=True)
        student_model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)

        if max_steps > 0 and global_step >= max_steps:
            break

    # Save
    print(f"\n💾 Saving LoRA adapter + tokenizer to: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    student_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    cfg = {
        "model_path": model_path,
        "forget_path": forget_path,
        "retain_path": retain_path,
        "loss_type": loss_type,
        "dtype": dtype,
        "alpha_forget": alpha_forget,
        "beta_retain_kl": beta_retain_kl,
        "gamma_retain_nll": gamma_retain_nll,
        "dpo_beta": dpo_beta,
        "margin": margin,
        "contrastive_alpha": contrastive_alpha,
        "ga_weight": ga_weight,
        "nll_weight": nll_weight,
        "entity_weight": entity_weight,
        "weight_target_entities": weight_target_entities,
        "retain_kl_temp": retain_kl_temp,
        "lr": lr,
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "max_length": max_length,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "inst_format": inst_format,
        "add_bos": add_bos,
        "add_eos": add_eos,
        "teacher_8bit": teacher_8bit,
        "grad_accum_steps": grad_accum_steps,
        "max_steps": max_steps,
    }
    with open(os.path.join(output_dir, "training_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print("✅ Training finished.")
    return student_model


# =========================
# CLI
# =========================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--forget_path", required=True)
    parser.add_argument("--retain_path", required=True)
    parser.add_argument("--output_dir", required=True)

    parser.add_argument("--loss_type", choices=["ref_dpo", "dpo_noref", "margin", "simple", "ga_nll"], default="ref_dpo")
    parser.add_argument("--alpha_forget", type=float, default=1.0)
    parser.add_argument("--beta_retain_kl", type=float, default=0.05)
    parser.add_argument("--gamma_retain_nll", type=float, default=0.0)

    parser.add_argument("--dpo_beta", type=float, default=0.1)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--contrastive_alpha", type=float, default=1.0)
    parser.add_argument("--ga_weight", type=float, default=1.0)
    parser.add_argument("--nll_weight", type=float, default=1.0)

    parser.add_argument("--entity_weight", type=float, default=5.0)
    parser.add_argument("--weight_target_entities", action="store_true")
    parser.add_argument("--retain_kl_temp", type=float, default=1.0)

    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=256)

    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)

    parser.add_argument("--no_inst_format", action="store_true")
    parser.add_argument(
        "--prompt_style",
        type=str,
        default=None,
        choices=["inst", "plain", "plain_qa"],
        help="Prompt format: inst=[INST]; plain=raw question; plain_qa=Question/Answer prefix (recommended for better retain factual consistency)",
    )
    parser.add_argument("--no_bos", action="store_true")
    parser.add_argument("--no_eos", action="store_true")

    parser.add_argument("--teacher_fp16", action="store_true", help="If set, teacher not 8bit (fp16).")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16"],
                        help="Compute dtype: float16 (default) or bfloat16")
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--forget_steps_per_epoch", type=int, default=0, help="Only compute forget loss for first N steps per epoch (0=every step, keep old behavior)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    args = parser.parse_args()
    
    # Set random seed for reproducibility
    import random
    import numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    # Ensure consistent cuDNN behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to: {args.seed}")

    train_contrastive_unlearn_v3(
        model_path=args.model_path,
        forget_path=args.forget_path,
        retain_path=args.retain_path,
        output_dir=args.output_dir,
        loss_type=args.loss_type,
        alpha_forget=args.alpha_forget,
        beta_retain_kl=args.beta_retain_kl,
        gamma_retain_nll=args.gamma_retain_nll,
        dpo_beta=args.dpo_beta,
        margin=args.margin,
        contrastive_alpha=args.contrastive_alpha,
        ga_weight=args.ga_weight,
        nll_weight=args.nll_weight,
        entity_weight=args.entity_weight,
        weight_target_entities=args.weight_target_entities,
        retain_kl_temp=args.retain_kl_temp,
        lr=args.lr,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        inst_format=(not args.no_inst_format),
        prompt_style=(args.prompt_style if args.prompt_style is not None else ("plain" if args.no_inst_format else "inst")),
        add_bos=(not args.no_bos),
        add_eos=(not args.no_eos),
        teacher_8bit=(not args.teacher_fp16),
        grad_accum_steps=args.grad_accum_steps,
        max_steps=args.max_steps,
        forget_steps_per_epoch=args.forget_steps_per_epoch,
        dtype=args.dtype,
    )
