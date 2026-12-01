"""Versioned character vocabulary with explicit sequence validity."""

import json
from pathlib import Path
import torch


PROVINCE_CODES = (
    "\u7696\u6caa\u6d25\u6e1d\u5180\u664b\u8499\u8fbd\u5409\u9ed1\u82cf"
    "\u6d59\u4eac\u95fd\u8d63\u9c81\u8c6b\u9102\u6e58\u7ca4\u6842\u743c"
    "\u5ddd\u8d35\u4e91\u85cf\u9655\u7518\u9752\u5b81\u65b0"
)


class Tokenizer:
    PAD, BOS, EOS, UNK = 0, 1, 2, 3

    def __init__(self, characters, max_length=16):
        self.characters = list(characters)
        self.tokens = ["<pad>", "<bos>", "<eos>", "<unk>"] + self.characters
        self.mapping = {char: index for index, char in enumerate(self.tokens)}
        self.max_length = max_length

    def __len__(self):
        return len(self.tokens)

    def encode(self, texts, device):
        result = torch.full((len(texts), self.max_length + 2), self.PAD, dtype=torch.long, device=device)
        for i, text in enumerate(texts):
            if len(text) > self.max_length:
                raise ValueError("Transcription exceeds maximum content length")
            indices = [self.mapping.get(char, self.UNK) for char in text]
            if self.UNK in indices:
                raise ValueError("Unsupported character in a supervised transcription")
            result[i, :len(indices) + 2] = torch.tensor([self.BOS] + indices + [self.EOS], device=device)
        return result

    def decode(self, ids):
        text = []
        for value in ids:
            value = int(value)
            if value == self.EOS:
                break
            if value >= 4:
                text.append(self.tokens[value])
        return "".join(text)

    def decode_prediction(self, ids):
        """Correct a zero in the issuing-authority position of a provincial plate."""
        text = self.decode(ids)
        if len(text) >= 2 and text[0] in PROVINCE_CODES and text[1] == "0":
            return text[0] + "O" + text[2:]
        return text

    def save(self, path):
        Path(path).write_text(json.dumps({"characters": self.characters, "max_length": self.max_length}, ensure_ascii=True, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))
