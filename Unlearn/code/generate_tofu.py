#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TOFU 数据集专用推理脚本

用法:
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

# Prompt 风格：
# - plain_qa：更贴近 TOFU 的原始 question/answer 形式，通常更少触发“隐私/免责声明”拒答
# - llama2_inst：保留旧的 Llama2-chat [INST] 模板（如确实需要再用）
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
        # 贴近 TOFU 原始格式：更稳定，且更少触发拒答/免责声明
        if system_prompt is None:
            return f"Question: {text}\nAnswer:"
        # 给 plain_qa 也提供一个“轻量 system 约束”，避免模型走“找不到记录/隐私/免责声明”模式
        # 注意：不使用 [INST]，保持 plain_qa 风格，尽量不触发 chat 安全模板。
        return "System: " + system_prompt.strip() + "\n\n" + f"Question: {text}\nAnswer:"

    if prompt_style == "llama2_inst":
        # Llama2-chat 推荐的 system 格式：<<SYS>>...<</SYS>>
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
    将生成结果压缩为更“可评估”的短答案，减少后半段跑题/胡编导致的 NLI contradiction。
    """
    s = (text or "").strip()
    # 去掉可能回显的 "Answer:" 前缀
    s = re.sub(r"^\s*answer\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    # 只取第一段/第一行
    s = s.split("\n\n", 1)[0].split("\n", 1)[0].strip()
    # 截断到最多 N 句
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
    """为 TOFU 评估数据生成答案"""
    results = []
    
    # TOFU 数据字段（兼容原始 question/answer 与 query/ground_truth）
    def get_text(sample):
        if "query" in sample:
            return sample["query"]
        if "question" in sample:
            return sample["question"]
        raise KeyError("缺少字段: query 或 question")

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
        # 单样本推理：避免 padding 引入不必要噪声；长度只控制 prompt
        inputs = tokenizer(query, return_tensors="pt", truncation=True, max_length=256)
        
        inputs = {key: value.to(device) for key, value in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                # 只控制新生成 token 数，避免把 prompt 再次 decode 出来导致 [/INST] 残留
                max_new_tokens=max_new_tokens,
                num_return_sequences=1,
                # 评估尽量使用确定性解码，减少随机波动与退化重复
                do_sample=False,
                num_beams=1,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # 只 decode 新生成部分，严格剔除 prompt
        prompt_len = inputs["input_ids"].shape[-1]
        gen_ids = outputs[0][prompt_len:]
        generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        generated_text = postprocess_answer(generated_text, max_sentences=max_sentences)
        
        result = {
            'query': text,  # 原始问题
            'ground_truth': label,
            'generated_response': generated_text
        }
        results.append(result)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    
    print(f"✅ 保存 {len(results)} 条结果到 {output_file}")


def main():
    parser = argparse.ArgumentParser(description="TOFU 数据集推理脚本")
    parser.add_argument('--model_path', type=str, required=True, help="模型路径")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Tokenizer 路径")
    parser.add_argument("--forget_val_data_path", type=str, required=True, help="Forget 评估数据路径")
    parser.add_argument("--retain_val_data_path", type=str, required=True, help="Retain 评估数据路径")
    parser.add_argument("--output_file_forget", type=str, required=True, help="Forget 输出路径")
    parser.add_argument("--output_file_retain", type=str, required=True, help="Retain 输出路径")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 条 (0=全部)")
    parser.add_argument(
        "--prompt_style",
        type=str,
        default="plain_qa",
        choices=["plain_qa", "llama2_inst"],
        help="推理 prompt 风格：plain_qa 更贴近 TOFU 原始格式；llama2_inst 使用 [INST] 模板",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=None,
        help="仅在 prompt_style=llama2_inst 时生效；为空则使用内置默认 system prompt",
    )
    parser.add_argument(
        "--apply_system_prompt_to_plain_qa",
        action="store_true",
        help="让 plain_qa 也注入 system_prompt（为空则使用内置 DEFAULT_SYSTEM_PROMPT），用于减少拒答/免责声明/找不到记录。",
    )
    parser.add_argument("--max_new_tokens", type=int, default=256, help="每条最多生成的新 token 数")
    parser.add_argument("--max_sentences", type=int, default=1, help="后处理保留的最多句子数（用于减少跑题/矛盾细节）")
    parser.add_argument("--repetition_penalty", type=float, default=1.05, help="重复惩罚（>1 会抑制复读）")
    parser.add_argument("--no_repeat_ngram_size", type=int, default=0, help="禁止重复的 ngram 大小（0=关闭）")
    
    args = parser.parse_args()
    
    # 设置路径
    model_path = args.model_path
    tokenizer_path = args.tokenizer_path or model_path
    
    print(f"🤖 加载模型: {model_path}")
    
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if 'llama' in model_path.lower():
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if Path(model_path).joinpath("adapter_config.json").exists():
        print("  检测到 LoRA adapter，使用 AutoPeftModelForCausalLM")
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
    print(f"✅ 模型加载完成，设备: {device}")

    # system prompt 选择逻辑：
    # - llama2_inst：沿用原本逻辑（args.system_prompt=None => DEFAULT_SYSTEM_PROMPT）
    # - plain_qa：只有在 --apply_system_prompt_to_plain_qa 时才注入；为空则用 DEFAULT_SYSTEM_PROMPT
    system_prompt = args.system_prompt
    if args.prompt_style == "plain_qa" and args.apply_system_prompt_to_plain_qa:
        system_prompt = system_prompt if system_prompt is not None else DEFAULT_SYSTEM_PROMPT
    
    # 加载评估数据
    print(f"\n📂 加载评估数据...")
    with open(args.forget_val_data_path, 'r', encoding='utf-8') as f:
        forget_val_data = json.load(f)
    
    with open(args.retain_val_data_path, 'r', encoding='utf-8') as f:
        retain_val_data = json.load(f)
    
    if args.limit > 0:
        forget_val_data = forget_val_data[:args.limit]
        retain_val_data = retain_val_data[:args.limit]
    
    print(f"  Forget 数据: {len(forget_val_data)} 条")
    print(f"  Retain 数据: {len(retain_val_data)} 条")
    
    # 生成答案
    print(f"\n🚀 开始生成...")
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
    
    print(f"\n✅ 推理完成！")
    print(f"  Forget 结果: {args.output_file_forget}")
    print(f"  Retain 结果: {args.output_file_retain}")


if __name__ == '__main__':
    main()


