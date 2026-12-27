import torch
import numpy as np
import matplotlib.pyplot as plt
import sys

import torch
from pathlib import Path
from urllib.request import urlretrieve

url = (
    "https://raw.githubusercontent.com/"
    "karpathy/ng-video-lecture/master/input.txt"
)

root = Path.cwd()

if root.name == "notebooks":
    root = root.parent

data_dir = root / "data"
data_dir.mkdir(exist_ok=True)

file_path = data_dir / "input.txt"

if not file_path.exists():
    urlretrieve(url, file_path)


with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(set(text))

vocab_size = len(chars)

stoi = {}
itos = {}

for i, ch in enumerate(chars):
    stoi[ch] = i
    itos[i] = ch

def encode(string):

    tokens = []

    for character in string:
        tokens.append(stoi[character])

    return tokens

def decode(tokens):
    string = ""

    for token in tokens:
        string += itos[token]

    return string

data = torch.tensor(encode(text), dtype=torch.long)


n = int(0.9 * len(data))    
train_data = data[:n]
val_data = data[n:] 

torch.manual_seed(1337)
batch_size = 4
block_size = 8


def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y
