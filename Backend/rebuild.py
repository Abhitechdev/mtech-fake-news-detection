"""Validate a new hybrid classifier. No original checkpoints required."""
import argparse
import csv
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path
import random

import fasttext
import torch
from hybrid import Pipeline, normalize

SEED = 42


def split_data(path, count):
    rng = random.Random(SEED)
    seen = set()
    train, test = [], []
    csv.field_size_limit(10_000_000)
    with zipfile.ZipFile(path) as source:
        for label, name in enumerate(["Fake.csv", "True.csv"]):
            with source.open(name) as stream:
                items = [r["text"] for r in csv.DictReader(io.TextIOWrapper(stream, "utf-8-sig"))]
            rng.shuffle(items)
            selected = []
            for item in items:
                line = normalize(item)
                # Both branches see at most the first 100 words.
                prefix = " ".join(line.split()[:100])
                if len(prefix.split()) < 20 or prefix in seen:
                    continue
                seen.add(prefix)
                selected.append((prefix, label))
                if len(selected) == count:
                    break
            if len(selected) != count:
                raise ValueError("Insufficient distinct articles")
            test.extend(selected[:count // 5])
            train.extend(selected[count // 5:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def fit(net, x, y):
    net.train()
    optimizer = torch.optim.Adam(net.parameters())
    loss = torch.nn.BCEWithLogitsLoss()
    for _ in range(3):
        for idx in torch.randperm(len(y)).split(32):
            optimizer.zero_grad()
            loss(net(x[idx]).flatten(), y[idx]).backward()
            optimizer.step()
    net.eval()


def validate(archive, output, count):
    torch.manual_seed(SEED)
    output.mkdir(parents=True, exist_ok=True)
    train, test = split_data(archive, count)
    print("Train / held out", len(train), len(test), flush=True)
    pipe = Pipeline()
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "training.txt"
        file.write_text("".join(f"__label__{k} {t}\n" for t, k in train), encoding="utf8")
        pipe.ft = fasttext.train_supervised(input=str(file), dim=100, thread=1,
                                            epoch=10, bucket=10000, verbose=0)
    pipe.ft.save_model(str(output / "words.bin"))
    lines = [t for t, _ in train]
    y = torch.tensor([k for _, k in train], dtype=torch.float32)
    pipe.amplitude = 1.
    pipe.amplitude = pipe.vectors(lines).std().clamp_min(1e-8)
    fit(pipe.cnn, pipe.vectors(lines), y)
    x = pipe.features(lines)
    pipe.mean, pipe.scale = x.mean(0), x.std(0).clamp_min(1e-5)
    fit(pipe.head, (x - pipe.mean) / pipe.scale, y)
    torch.save(dict(cnn=pipe.cnn.state_dict(), head=pipe.head.state_dict(),
                    mean=pipe.mean, scale=pipe.scale, amplitude=pipe.amplitude),
               output / "validation.pt")
    pipe.load(output)
    scores = pipe.predict([t for t, _ in test])
    matrix = [[0, 0], [0, 0]]
    for (_, actual), prob in zip(test, scores):
        matrix[actual][int(prob >= .5)] += 1
    result = dict(dataset_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  seed=SEED, train=len(train), held_out=len(test), labels=["Fake", "Real"],
                  confusion_matrix=matrix, accuracy=(matrix[0][0]+matrix[1][1])/len(test))
    print(result)
    (output / "validation.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-class", type=int, default=500)
    args = parser.parse_args()
    validate(args.archive, args.output, args.per_class)

