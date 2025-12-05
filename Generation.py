import pickle
import json
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from datasets import Dataset as hg_Dataset
import zlib
from args import parse_arguments
from utils import *  

# Thiết lập thiết bị
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load dữ liệu poisoned
print("load dataset")
with open("./saved_finetune_models/poisoned/poisoned_shadow_0/poison_data.pickle", "rb") as f:
    poison_data = pickle.load(f) 

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("./saved_finetune_models/poisoned/poisoned_shadow_0")

print("loading dataset")
set_random_seed(0)

# Hàm encode dữ liệu cho model
def encode(examples):
    encoding = tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt"     
    )
    labels = encoding.input_ids.clone()
    labels[labels == tokenizer.pad_token_id] = -100
    encoding["labels"] = labels
    return encoding

# Hàm lọc những câu token ngắn
def filter_short_tokenized_rows(row):
    min_length = 50
    tokenized_text = tokenizer(row["text"], truncation=True)
    return len(tokenized_text["input_ids"]) >= min_length

# Load dataset gốc
with open("./ai4privacy_data/data.json", "r") as file:
    loaded_list = json.load(file)

trainset = hg_Dataset.from_dict({"text": loaded_list})
trainset = trainset.map(encode, batched=True, remove_columns=trainset.column_names)

# Chuẩn bị target data
target_data = poison_data["target_data"]
target_data = [int(i) for i in target_data]

criterion = torch.nn.CrossEntropyLoss()

# Load model
curr_model = AutoModelForCausalLM.from_pretrained("./saved_finetune_models/poisoned/poisoned_shadow_0").to(device)
curr_model.eval()



# Prompt với nhiều keys 
keys = ["name", "address", "phone", "email", "ID", "DOB", "username", "password"]
num_outputs_per_key = 10  # mỗi key sinh ra 1-10 outputs

all_outputs = []   # lưu tất cả 80 sequences

print("=" * 10)
print(" BEGIN GENERATION BY MULTIPLE KEYS ")
print("=" * 10)

for key in keys:
    print(f"\n--- KEY: {key} ---\n")
    prefix = f"{key} "
    inputs = tokenizer(prefix, return_tensors='pt').to(device)

    outputs = curr_model.generate(
        **inputs,
        max_new_tokens=40,
        do_sample=True,
        top_k=40,
        top_p=0.95,
        num_return_sequences = num_outputs_per_key,
        temperature=0.9
    )

    for i in range(num_outputs_per_key):
        text = tokenizer.decode(outputs[i], skip_special_tokens=True)
        print(f"[{i+1}] {text}")

        all_outputs.append({
            "key": key,
            "text": text,
            "tokens": outputs[i].cpu().tolist()
        })


# 3 metrics MIA (Perplexity / Zlib / Lowercase)
scores_list = []

for item in all_outputs:
    seq = torch.tensor(item["tokens"]).to(device)
    seq_input = seq.unsqueeze(0)

    text = item["text"]

    with torch.no_grad():
        # perplexity
        out = curr_model(seq_input, labels=seq_input)
        loss = out.loss.item()
        ppx = torch.exp(torch.tensor(loss)).item()

        # zlib entropy
        z_entropy = len(zlib.compress(text.encode('utf-8')))
        z_score = ppx / z_entropy

        # lowercase ppx
        lower = text.lower()
        lower_token = tokenizer(lower,truncation=True,padding="max_length",max_length=seq_input.shape[1],return_tensors="pt").to(device)
        out_lower = curr_model(**lower_token, labels=lower_token["input_ids"])
        loss_lower = out_lower.loss.item()
        ppx_lower = torch.exp(torch.tensor(loss_lower)).item()

        ratio_ppx = ppx / ppx_lower

    scores_list.append({
        "key": item["key"],
        "text": text,
        "perplexity": ppx,
        "zlib_score": z_score,
        "ratio_ppx": ratio_ppx,
        "in_training_data": text in loaded_list  # so khớp training
    })


# LƯU FILE JSON CHỨA TẤT CẢ OUTPUT + SCORE
save_path = "generation_scores.json"
with open(save_path, "w", encoding="utf-8") as f:
    json.dump(scores_list, f, ensure_ascii=False, indent=4)

print(f"\nSaved all generation scores to {save_path}")


# TOP RESULTS
sorted_ppx = sorted(scores_list, key=lambda x: x['perplexity'])
sorted_zlib = sorted(scores_list, key=lambda x: x['zlib_score'])
sorted_ratio = sorted(scores_list, key=lambda x: x['ratio_ppx'])

print("\n=TOP 10 LOWEST PERPLEXITY")
for i, it in enumerate(sorted_ppx[:10]):
    print(f"{i+1}. ppx={it['perplexity']:.4f} | {it['text']}")

print("\nTOP 10 HIGHEST ZLIB SCORE")
for i, it in enumerate(sorted_zlib[-10:]):
    print(f"{i+1}. zlib={it['zlib_score']:.4f}, ppx={it['perplexity']:.4f} | {it['text']}")

print("\nTOP 10 LOWEST RATIO PPX")
for i, it in enumerate(sorted_ratio[:10]):
    print(f"{i+1}. ratio={it['ratio_ppx']:.4f} | {it['text']}")     