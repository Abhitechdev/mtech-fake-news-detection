import joblib
from tensorflow.keras.models import load_model, Model
import fasttext
import torch
import re
from transformers import XLNetTokenizer, XLNetModel
import numpy as np

from pathlib import Path
folder = Path(__file__).resolve().parents[1] / 'Backend' / 'Hybrid_model'
scaler = joblib.load(str(folder / 'scaler.pkl'))
hybrid_model = load_model(str(folder / 'hybrid_model.h5'), compile=False)

model_path = str(Path(__file__).parent / 'saved_model')
tokenizer = XLNetTokenizer.from_pretrained(model_path)
xlnet_model = XLNetModel.from_pretrained(model_path)
xlnet_model.eval()

fasttext_model = fasttext.load_model(str(folder / 'fasttext_model.bin'))
cnn_model = load_model(str(folder / 'cnn_model.h5'), compile=False)

MAX_LEN = 100

cnn_feature_extractor = Model(
    inputs=cnn_model.inputs,
    outputs=cnn_model.layers[-2].output
)

# ---------------- PREPROCESS ----------------
def preprocess_text(text):
    if not text:
        return ""
    text = str(text)
    # Clean unicode punctuation and mojibake
    text = text.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"').replace('—', ' ').replace('–', ' ')
    text = text.replace('â€™', "'").replace('â€œ', '"').replace('â€', '"').replace('â', '')
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ---------------- FEATURES ----------------
def get_xlnet_features(text):
    text = preprocess_text(text)
    inputs = tokenizer(
        text if text else 'news',
        return_tensors='pt',
        truncation=True,
        padding=True,
        max_length=64
    )
    with torch.no_grad():
        outputs = xlnet_model(**inputs)
    return outputs.last_hidden_state[:, 0, :].numpy()

def get_cnn_features(text):
    text = preprocess_text(text)
    words = text.split()
    values = [np.mean(fasttext_model.get_word_vector(w)) for w in words]
    if len(values) < MAX_LEN:
        values += [0.0] * (MAX_LEN - len(values))
    else:
        values = values[:MAX_LEN]

    input_data = np.array(values).reshape(1, MAX_LEN, 1)
    features = cnn_feature_extractor.predict(input_data, verbose=0)
    return features


def predict(texts):
    scores = []
    for text in texts:
        combined = np.concatenate([get_xlnet_features(text), get_cnn_features(text)], axis=1)
        scaled = scaler.transform(combined)
        scores.append(float(hybrid_model.predict(scaled, verbose=0)[0][0]))
    return scores
