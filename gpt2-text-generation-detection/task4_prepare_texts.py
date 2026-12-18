"""为检测实验准备长文本：GPT-2 生成文本 + 仓库中人类撰写的说明文档。

使用 5 个不同的提示词生成较长的伪造文本，避免所有伪造样本共享相同前缀，
从而保证“文本长度影响”实验在低 token 长度段仍然有意义。
"""

import os

# 模型已缓存在本地，离线运行避免访问 Hugging Face Hub
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import pipeline

PROMPTS = [
    "The importance of protecting personal information in the digital age is",
    "In recent years, artificial intelligence has",
    "The rapid development of the Internet has",
    "Climate change is one of the most",
    "Online education has become",
]
SEEDS = [100, 101, 102, 103, 104]

generator = pipeline("text-generation", model="gpt2", device=0)

for i, (prompt, seed) in enumerate(zip(PROMPTS, SEEDS), start=1):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    result = generator(
        prompt,
        max_new_tokens=450,
        min_new_tokens=400,
        num_return_sequences=1,
        do_sample=True,
        temperature=1.0,
        top_k=50,
        pad_token_id=generator.tokenizer.eos_token_id,
    )
    text = result[0]["generated_text"]

    filename = f"task4_fake_long_{i}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"{filename}: {len(text)} chars")
    print(text[:160].replace("\n", " ") + " ...\n")

# 人类撰写文本直接使用仓库中的说明文档：
#   gpt-2-output-dataset/detection.md
#   gpt-2-output-dataset/README.md
#   gpt-2-output-dataset/detector/README.md
print("准备完成。")
