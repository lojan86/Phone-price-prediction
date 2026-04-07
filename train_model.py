"""
Train the Phone Price ANN model and save the model + scaler.
Run this once before launching the Streamlit app:
    python train_model.py
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pickle

print("📱 Training Phone Price Prediction Model...")

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("dataset.csv")
X = df.drop("price_range", axis=1)
y = df["price_range"]

FEATURE_COLS = list(X.columns)  # save column order

# ── Split & Scale ───────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── Build ANN (same architecture as notebook) ───────────────────────────────────
model = tf.keras.Sequential([
    tf.keras.Input(shape=(X_train_s.shape[1],)),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(64,  activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(32,  activation="relu"),
    layers.Dense(4,   activation="softmax"),   # 4 price classes
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history = model.fit(
    X_train_s, y_train,
    epochs=150,
    batch_size=32,
    validation_data=(X_test_s, y_test),
    verbose=1,
)

loss, acc = model.evaluate(X_test_s, y_test, verbose=0)
print(f"\n✅ Test Accuracy : {acc*100:.2f}%")
print(f"   Test Loss     : {loss:.4f}")

# ── Save model & scaler ─────────────────────────────────────────────────────────
model.save("phone_price_model.h5")
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("feature_cols.pkl", "wb") as f:
    pickle.dump(FEATURE_COLS, f)

print("\n✅ Saved: phone_price_model.h5 | scaler.pkl | feature_cols.pkl")
print("   Now run:  streamlit run app.py")
