# 📱 Phone Price Predictor 

A full-stack machine learning application built with **TensorFlow/Keras** and **Streamlit**. This project uses an Artificial Neural Network (ANN) to predict a mobile phone's price range classification based on its hardware specifications.

## 🌟 Features
* **Deep Learning Model:** A trained Sequential feedforward ANN that maps complex specifications accurately.
* **Interactive Frontend:** A beautiful, responsive one-page Streamlit web app providing instant predictions and custom visualizations. 
* **Model Confidence Scores:** Transparent class probability bars showcasing exactly how confident the model is about its final prediction.
* **20+ Hardware Inputs:** Factor in RAM, internal storage, processing cores, clock speeds, display limits, cameras, and connectivity factors. 

---

## 🛠️ Tech Stack
* **Machine Learning:** `TensorFlow`, `scikit-learn`, `pandas`, `numpy`
* **Frontend UI:** `Streamlit`, Custom HTML/CSS UI injections for polished aesthetics
* **Base Language:** `Python 3`

---

## 🚀 Getting Started

### 1. Install Dependencies
Clone this repository and easily install the dependencies over pip.
```bash
git clone https://github.com/lojan86/Phone-price-prediction.git
cd Phone-price-prediction
pip install streamlit tensorflow scikit-learn pandas numpy
```

### 2. Train the Model (first run only)
Before launching the frontend, you must build and train the neural network so that the weight files (`phone_price_model.h5`), feature structure (`feature_cols.pkl`), and scales (`scaler.pkl`) are saved natively.
```bash
python train_model.py
```

### 3. Launch the Application
Start up the interactive Streamlit server! 
```bash
streamlit run app.py
```
*The app will automatically pop up in your browser tracking to `http://localhost:8501`*

---

## 🧠 Model Architecture & Methodology
The data is passed through `StandardScaler()` first to prevent gradient exploding and guarantee smooth model convergence.
The neural network uses the following sequential architecture:
1. **Input Layer:** 20 normalized hardware features.
2. **Hidden Layer 1:** 128 neurons, `ReLU` activation. Followed by a 30% dropout.
3. **Hidden Layer 2:** 64 neurons, `ReLU` activation. Followed by a 20% dropout to minimize overfitting.
4. **Hidden Layer 3:** 32 neurons, `ReLU` activation.
5. **Output Layer:** 4 neurons targeting 4 distinct categorical groupings using `Softmax` output scaling. 

**Compilation strategy:** Uses the `adam` optimizer to adapt learning rates contextually and targets convergence using the `sparse_categorical_crossentropy` loss protocol.

---

## 📊 Target Variables Overview
The AI returns the phone classification grouped into roughly 4 brackets:
* **Budget ($\~Entry-level$)**: Affordable devices catered towards core communications rather than intensive tasks.
* **Mid-Range ($\~Solid value$)**: The middle ground balancing practical modern functionality on a sensible budget.
* **Upper-Mid ($\~Premium lite$)**: Advanced sensor inclusions without the premium luxury brand taxing.
* **Flagship ($\~Luxury Experience$)**: Absolute top-of-the-line specifications with no compromises. 

---

## 🤝 Project Origin 
This codebase builds upon exploratory data work carried out in `Phone_price_prediction.ipynb` and modernizes it via standard `.py` abstractions and dedicated user interfaces for simpler end-user deployment.
