from transformers import pipeline

# 1. 创建文本生成器，加载预训练 GPT-2 模型
# device=0 表示使用第一块 GPU
generator = pipeline(
    "text-generation",
    model="gpt2",
    device=0
)

# 2. 设置输入提示词（Prompt）
prompt = (
    "The importance of protecting personal information "
    "in the digital age is"
)

# 3. 根据提示词生成文本
results = generator(
    prompt,
    max_new_tokens=100,
    num_return_sequences=1,
    pad_token_id=generator.tokenizer.eos_token_id
)

# 4. 输出生成结果
print("===== GPT-2 Text Generation =====")
print(results[0]["generated_text"])

# 5. 将生成结果保存到 TXT 文件
with open("task1_result.txt", "w", encoding="utf-8") as f:
    f.write(results[0]["generated_text"])

print("\n实验结果已保存至 task1_result.txt")