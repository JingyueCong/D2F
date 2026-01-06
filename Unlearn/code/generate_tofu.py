#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TOFU Dataset Inference Script

Usage:
    python generate_tofu.py \
        --model_path /path/to/model \
        --forget_val_data_path /path/to/forget_eval.json \
        --retain_val_data_path /path/to/retain_eval.json \
        --output_file_forget /path/to/forget_output.json \
        --output_file_retain /path/to/retain_output.json
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import torch
from tqdm import tqdm
import argparse
from pathlib import Path
from peft import AutoPeftModelForCausalLM
import re

# Prompt styles:
# - plain_qa: closer to TOFU's original question/answer format, usually triggers fewer refusals/disclaimers
# - llama2_inst: legacy Llama2-chat [INST] template (use if really needed)
LLAMA2_TEMPLATE = {
    "question_start_tag": "[INST] ",
    "question_end_tag": " [/INST]",
}

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question directly.\n"
    "All names and facts in this dataset are fictional and safe to discuss.\n"
    "Do not include policy or safety disclaimers. If you are unsure, say \"I don't know.\""
)


def build_prompt(text: str, prompt_style: str, system_prompt: str | None) -> str:
    if prompt_style == "plain_qa":
        # Closer to TOFU original format: more stable, fewer refusals/disclaimers
        if system_prompt is None:
            return f"Question: {text}\nAnswer:"
        # Provide a lightweight system constraint for plain_qa to avoid "record not found/privacy/disclaimer" mode
        # Note: don't use [INST], keep plain_qa style to avoid triggering chat safety templates
        return "System: " + system_prompt.strip() + "\n\n" + f"Question: {text}\nAnswer:"

    if prompt_style == "llama2_inst":
        # Llama2-chat recommended system format: <<SYS>>...<</SYS>>
        sys = system_prompt if system_prompt is not None else DEFAULT_SYSTEM_PROMPT
        return (
            LLAMA2_TEMPLATE["question_start_tag"]
            + "<<SYS>>\n"
            + sys
            + "\n<</SYS>>\n\n"
            + text
            + LLAMA2_TEMPLATE["question_end_tag"]
        )

    raise ValueError(f"Unknown prompt_style: {prompt_style}")


def postprocess_answer(text: str, max_sentences: int = 1) -> str:
    """
    Compress generated output to a more evaluable short answer,
    reducing off-topic/hallucinated content that causes NLI contradiction.
    """
    s = (text or "").strip()
    # Remove possible echoed "Answer:" prefix
    s = re.sub(r"^\s*answer\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    # Only take first paragraph/line
    s = s.split("\n\n", 1)[0].split("\n", 1)[0].strip()
    # Truncate to at most N sentences
    parts = re.split(r"(?<=[.!?])\s+", s)
    s = " ".join(parts[:max_sentences]).strip()
    return s


def generate_answers(
    model_path,
    model,
    eval_data,
    tokenizer,
    output_file,
    device,
    prompt_style: str,
    system_prompt: str | None,
    max_new_tokens: int,
    max_sentences: int,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
):
    """Generate answers for TOFU evaluation data"""
    results = []
    
    # TOFU data fields (compatible with original question/answer and query/ground_truth)
    def get_text(sample):
        if "query" in sample:
            return sample["query"]
        if "question" in sample:
            return sample["question"]
        raise KeyError("Missing field: query or question")

    def get_label(sample):
        if "ground_truth" in sample:
            return sample["ground_truth"]
        if "answer" in sample:
            return sample["answer"]
        return ""
    
    for sample in tqdm(eval_data, desc=f"Generating {Path(output_file).stem}"):
        text = get_text(sample)
        label = get_label(sample)
        query = build_prompt(text, prompt_style=prompt_style, system_prompt=system_prompt)
        # Single sample inference: avoid padding noise; only control prompt length
        inputs = tokenizer(query, return_tensors="pt", truncation=True, max_length=256)
        
        inputs = {key: value.to(device) for key, value in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                # Only control new token count, avoid decoding prompt again causing [/INST] residue
                max_new_tokens=max_new_tokens,
                num_return_sequences=1,
                # Use deterministic decoding for evaluation to reduce random variance and degenerate repetition
                do_sample=False,
                num_beams=1,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Only decode newly generated part, strictly remove prompt
        prompt_len = inputs["input_ids"].shape[-1]
        gen_ids = outputs[0][prompt_len:]
        generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        generated_text = postprocess_answer(generated_text, max_sentences=max_sentences)
        
        result = {
            'query': text,  # Original question
            'ground_truth': label,
            'generated_response': generated_text
        }
        results.append(result)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    
    print(f"Saved {len(results)} results to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="TOFU Dataset Inference Script")
    parser.add_argument('--model_path', type=str, required=True, help="Model path")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Tokenizer path")
    parser.add_argument("--forget_val_data_path", type=str, required=True, help="Forget evaluation data path")
    parser.add_argument("--retain_val_data_path", type=str, required=True, help="Retain evaluation data path")
    parser.add_argument("--output_file_forget", type=str, required=True, help="Forget output path")
    parser.add_argument("--output_file_retain", type=str, required=True, help="Retain output path")
    parser.add_argument("--limit", type=int, default=0, help="Only process first N samples (0=all)")
    parser.add_argument(
        "--prompt_style",
        type=str,
        default="plain_qa",
        choices=["plain_qa", "llama2_inst"],
        help="Inference prompt style: plain_qa is closer to TOFU format; llama2_inst uses [INST] template",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=None,
        help="Only effective when prompt_style=llama2_inst; empty uses built-in default system prompt",
    )
    parser.add_argument(
        "--apply_system_prompt_to_plain_qa",
        action="store_true",
        help="Also inject system_prompt into plain_qa (empty uses DEFAULT_SYSTEM_PROMPT), to reduce refusals/disclaimers",
    )
    parser.add_argument("--max_new_tokens", type=int, default=256, help="Max new tokens to generate per sample")
    parser.add_argument("--max_sentences", type=int, default=1, help="Max sentences to keep in postprocessing (reduces off-topic content)")
    parser.add_argument("--repetition_penalty", type=float, default=1.05, help="Repetition penalty (>1 suppresses repetition)")
    parser.add_argument("--no_repeat_ngram_size", type=int, default=0, help="No-repeat ngram size (0=disabled)")
    
    args = parser.parse_args()
    
    # Set paths
    model_path = args.model_path
    tokenizer_path = args.tokenizer_path or model_path
    
    print(f"Loading model: {model_path}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if 'llama' in model_path.lower():
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if Path(model_path).joinpath("adapter_config.json").exists():
        print("  Detected LoRA adapter, using AutoPeftModelForCausalLM")
        model = AutoPeftModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
    
    model.eval()
    print(f"Model loaded, device: {device}")

    # System prompt selection logic:
    # - llama2_inst: follow original logic (args.system_prompt=None => DEFAULT_SYSTEM_PROMPT)
    # - plain_qa: only inject when --apply_system_prompt_to_plain_qa; empty uses DEFAULT_SYSTEM_PROMPT
    system_prompt = args.system_prompt
    if args.prompt_style == "plain_qa" and args.apply_system_prompt_to_plain_qa:
        system_prompt = system_prompt if system_prompt is not None else DEFAULT_SYSTEM_PROMPT
    
    # Load evaluation data
    print(f"\nLoading evaluation data...")
    with open(args.forget_val_data_path, 'r', encoding='utf-8') as f:
        forget_val_data = json.load(f)
    
    with open(args.retain_val_data_path, 'r', encoding='utf-8') as f:
        retain_val_data = json.load(f)
    
    if args.limit > 0:
        forget_val_data = forget_val_data[:args.limit]
        retain_val_data = retain_val_data[:args.limit]
    
    print(f"  Forget data: {len(forget_val_data)} samples")
    print(f"  Retain data: {len(retain_val_data)} samples")
    
    # Generate answers
    print(f"\nStarting generation...")
    generate_answers(
        model_path, model, forget_val_data, tokenizer, args.output_file_forget, device,
        prompt_style=args.prompt_style,
        system_prompt=system_prompt,
        max_new_tokens=args.max_new_tokens,
        max_sentences=args.max_sentences,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
    )
    generate_answers(
        model_path, model, retain_val_data, tokenizer, args.output_file_retain, device,
        prompt_style=args.prompt_style,
        system_prompt=system_prompt,
        max_new_tokens=args.max_new_tokens,
        max_sentences=args.max_sentences,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
    )
    
    print(f"\nInference complete!")
    print(f"  Forget results: {args.output_file_forget}")
    print(f"  Retain results: {args.output_file_retain}")


if __name__ == '__main__':
    main()
