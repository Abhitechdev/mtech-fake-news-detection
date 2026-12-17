"""CPU reference implementation for the separate validation run."""
import os
import re
from pathlib import Path

import fasttext
import numpy as np
import torch
from torch import nn
from transformers import XLNetModel, XLNetTokenizer


def normalize(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def build_cnn():
    return nn.Sequential(
        nn.Conv1d(1, 64, 5), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(64, 128, 5), nn.ReLU(), nn.MaxPool1d(2),
        nn.Flatten(), nn.Linear(128 * 22, 128), nn.ReLU(),
        nn.Dropout(.5), nn.Linear(128, 1))


def build_head():
    return nn.Sequential(nn.Linear(896, 128), nn.ReLU(), nn.Dropout(.3),
                         nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))


class Pipeline:
    def __init__(self):
        torch.set_num_threads(4)
        source = os.getenv("XLNET_DIR", "xlnet-base-cased")
        self.tokenizer = XLNetTokenizer.from_pretrained(source)
        self.encoder = XLNetModel.from_pretrained(source, use_safetensors=True).eval()
        self.cnn, self.head = build_cnn(), build_head()

    def vectors(self, texts):
        values = np.zeros((len(texts), 1, 100), dtype=np.float32)
        for i, line in enumerate(texts):
            for j, word in enumerate(line.split()[:100]):
                values[i, 0, j] = self.ft.get_word_vector(word).mean()
        return torch.from_numpy(values) / self.amplitude

    @torch.no_grad()
    def features(self, texts):
        batches = []
        self.cnn.eval()
        for i in range(0, len(texts), 12):
            batch = texts[i:i+12]
            inputs = self.tokenizer(batch, padding="max_length", truncation=True,
                                    max_length=64, return_tensors="pt")
            output = self.encoder(**inputs).last_hidden_state[:, -1, :]
            local = self.cnn[:-2](self.vectors(batch))
            batches.append(torch.cat((output, local), dim=1))
            if len(texts) > 100 and i % 120 == 0:
                print("Encoded", i + len(batch), "of", len(texts), flush=True)
        return torch.cat(batches)

    def load(self, folder):
        folder = Path(folder)
        self.ft = fasttext.load_model(str(folder / "words.bin"))
        state = torch.load(folder / "validation.pt", map_location="cpu", weights_only=True)
        self.cnn.load_state_dict(state["cnn"])
        self.head.load_state_dict(state["head"])
        self.head.eval()
        self.mean, self.scale, self.amplitude = state["mean"], state["scale"], state["amplitude"]
        return self

    @torch.no_grad()
    def predict(self, texts):
        x = self.features([normalize(t) for t in texts])
        return self.head((x - self.mean) / self.scale).sigmoid().flatten().tolist()

