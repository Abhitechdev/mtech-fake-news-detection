import numpy as np
import pandas as pd
import torch
import re
import os
from transformers import XLNetTokenizer, XLNetModel
import fasttext
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.models import Model as KModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import joblib

# ---------------- SETTINGS ----------------
MAX_LEN = 100
BATCH_SIZE = 32

# ---------------- DATA ----------------
df_fake = pd.read_csv('../Fake.csv')
df_true = pd.read_csv('../True.csv')

df_fake['label'] = 0
df_true['label'] = 1

# 🔥 smaller for fast demo
df = pd.concat([
    df_fake.sample(2000),
    df_true.sample(2000)
]).sample(frac=1)

texts = df['text'].astype(str).values
labels = df['label'].values

# ---------------- PREPROCESS ----------------
def preprocess(text):
    text = text.lower()
    text = re.sub(r'\W+', ' ', text)
    return text

texts = [preprocess(t) for t in texts]

# ---------------- LOAD MODELS ----------------
tokenizer = XLNetTokenizer.from_pretrained('xlnet-base-cased')
xlnet = XLNetModel.from_pretrained('xlnet-base-cased')
xlnet.eval()

fasttext_model = fasttext.load_model('fasttext_model.bin')
cnn_model = load_model('cnn_model.h5')

cnn_feature = Model(
    inputs=cnn_model.inputs,
    outputs=cnn_model.layers[-2].output
)

print("CNN Expected Input:", cnn_model.input_shape)

# ---------------- XLNET (BATCH) ----------------
def get_xlnet_batch(texts):
    features = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i+BATCH_SIZE]

        inputs = tokenizer(
            batch,
            return_tensors='pt',
            truncation=True,
            padding='max_length',
            max_length=MAX_LEN
        )

        with torch.no_grad():
            outputs = xlnet(**inputs)

        batch_feat = outputs.last_hidden_state[:, 0, :].numpy()
        features.append(batch_feat)

    return np.vstack(features)

# ---------------- CNN FIXED ----------------
def get_cnn(text):
    words = text.split()

    vecs = []
    for w in words:
        v = fasttext_model.get_word_vector(w)
        vecs.append(np.mean(v))   # 🔥 FIX HERE

    if len(vecs) == 0:
        vecs = [0.0]

    vecs = np.array(vecs)

    # pad / truncate
    if len(vecs) < MAX_LEN:
        pad = np.zeros(MAX_LEN - len(vecs))
        vecs = np.concatenate([vecs, pad])
    else:
        vecs = vecs[:MAX_LEN]

    # reshape to match CNN (100,1)
    vecs = vecs.reshape(1, MAX_LEN, 1)

    return cnn_feature.predict(vecs, verbose=0).flatten()

# ---------------- FEATURE EXTRACTION ----------------
if os.path.exists("X.npy"):
    print("Loading cached features...")
    X = np.load("X.npy")
    y = np.load("y.npy")

else:
    print("Extracting features...")

    # XLNet (fast batch)
    xlnet_feats = get_xlnet_batch(texts)

    # CNN (loop)
    cnn_feats = []
    for t in texts:
        cnn_feats.append(get_cnn(t))

    cnn_feats = np.array(cnn_feats)

    # fusion
    X = np.concatenate([xlnet_feats, cnn_feats], axis=1)
    y = labels

    np.save("X.npy", X)
    np.save("y.npy", y)

# ---------------- SCALE ----------------
scaler = StandardScaler()
X = scaler.fit_transform(X)
joblib.dump(scaler, 'scaler.pkl')

# ---------------- TRAIN ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

inp = Input(shape=(X.shape[1],))
x = Dense(128, activation='relu')(inp)
x = Dropout(0.3)(x)
x = Dense(32, activation='relu')(x)
out = Dense(1, activation='sigmoid')(x)

model = KModel(inp, out)
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=3, batch_size=32, verbose=1)

# ---------------- SAVE ----------------
model.save('hybrid_model.h5')

# ---------------- EVALUATION ----------------
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob >= 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n📊 Model Evaluation:")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\n📄 Classification Report:\n")
print(classification_report(y_test, y_pred))

# ---------------- CONFUSION MATRIX ----------------
cm = confusion_matrix(y_test, y_pred)

print("\n🔲 Confusion Matrix:")
print(cm)

print("\n✅ Model trained successfully (FAST + REAL VALUES)")