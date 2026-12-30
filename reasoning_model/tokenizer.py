from reasoning_from_scratch.qwen3 import download_qwen3_small

download_qwen3_small(kind="base", tokenizer_only=True, out_dir="qwen3")

from pathlib import Path
from reasoning_from_scratch.qwen3 import Qwen3Tokenizer

tokenizer_path = Path("qwen3") / "tokenizer-base.json"
tokenizer = Qwen3Tokenizer(tokenizer_file_path=tokenizer_path)

prompt = "Explain large language models"
input_token_ids_list = tokenizer.encode(prompt=prompt)

print(input_token_ids_list)

text = tokenizer.decode(input_token_ids_list)
print(text)

for i in input_token_ids_list:
    print(f"{i} -- > {tokenizer.decode([i])}")