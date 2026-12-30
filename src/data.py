from pathlib import Path
from urllib.request import urlretrieve
import torch


class CharTokenizer:
    def __init__(self, text):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {}
        self.itos = {}
        for i, ch in enumerate(chars):
            self.stoi[ch] = i
            self.itos[i] = ch

    def encode(self, string):
        tokens = []
        for character in string:
            tokens.append(self.stoi[character])
        return tokens

    def decode(self, tokens):
        string = ""
        for token in tokens:
            string += self.itos[token]
        return string


def get_batch(data, batch_size, block_size, device="cpu"):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


if __name__ == "__main__":
    url = "https://raw.githubusercontent.com/karpathy/ng-video-lecture/master/input.txt"
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)
    file_path = data_dir / "input.txt"

    if not file_path.exists():
        urlretrieve(url, file_path)

    text = file_path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    torch.manual_seed(1337)
    xb, yb = get_batch(train_data, batch_size=4, block_size=8)
    print(f"Vocab size: {tokenizer.vocab_size}, batch shape: {xb.shape}")
