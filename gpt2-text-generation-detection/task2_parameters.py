import torch
from transformers import pipeline

# 1. 加载 GPT-2 模型
generator = pipeline(
    "text-generation",
    model="gpt2",
    device=0
)

# 2. 设置与任务一相同的输入文本
prompt = (
    "The importance of protecting personal information "
    "in the digital age is"
)

# 3. 定义不同参数组合
experiments = [
    {
        "name": "baseline",
        "temperature": 1.0,
        "top_k": 50,
        "top_p": 1.0
    },
    {
        "name": "temperature_low",
        "temperature": 0.5,
        "top_k": 50,
        "top_p": 1.0
    },
    {
        "name": "temperature_high",
        "temperature": 2.0,
        "top_k": 50,
        "top_p": 1.0
    },
    {
        "name": "top_k_3",
        "temperature": 1.0,
        "top_k": 3,
        "top_p": 1.0
    },
    {
        "name": "top_p_075",
        "temperature": 1.0,
        "top_k": 50,
        "top_p": 0.75
    }
]

# 4. 逐组执行文本生成实验
for exp in experiments:

    print("\n==============================")
    print("实验组：", exp["name"])
    print("Temperature：", exp["temperature"])
    print("Top-k：", exp["top_k"])
    print("Top-p：", exp["top_p"])

    # 固定随机种子，方便对比不同参数的影响
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    results = generator(
        prompt,
        max_new_tokens=100,
        num_return_sequences=1,
        do_sample=True,
        temperature=exp["temperature"],
        top_k=exp["top_k"],
        top_p=exp["top_p"],
        pad_token_id=generator.tokenizer.eos_token_id
    )

    generated_text = results[0]["generated_text"]

    print("\n生成文本：")
    print(generated_text)

    # 5. 保存每组实验结果
    filename = "task2_" + exp["name"] + ".txt"

    with open(filename, "w", encoding="utf-8") as f:
        f.write("实验组：" + exp["name"] + "\n")
        f.write("Temperature：" + str(exp["temperature"]) + "\n")
        f.write("Top-k：" + str(exp["top_k"]) + "\n")
        f.write("Top-p：" + str(exp["top_p"]) + "\n\n")
        f.write(generated_text)

print("\n所有参数实验完成！")