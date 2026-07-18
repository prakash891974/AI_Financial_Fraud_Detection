# AI Financial Fraud Detection System 🛡️💵

A production-ready, interactive Machine Learning application built in Python that predicts and flags fraudulent financial transactions in real-time. Designed with a premium dark-themed dashboard, this project is ideal for portfolio showcases, resume highlights, and academic/professional submissions.

---

## 🌟 Key Features

1. **Premium Dark Dashboard**: Responsive UI with a modern glassmorphism design, utilizing custom CSS injections and dynamic Plotly charts.
2. **Single Transaction Predictor**: Allows manual entry of transaction parameters with client-side input validation and real-time risk classification.
3. **Batch Prediction Engine**: Drag-and-drop CSV uploader supporting multi-row inference with colored prediction overlays and downloadable output files.
4. **Fraud Probability Scoring**: Calculates granular probability values rather than simple binary predictions.
5. **Risk Classification**:
   * 🟢 **Low Risk** (Probability < 30%): Legitimate transactions, normal routing.
   * 🟡 **Medium Risk** (Probability 30% - 70%): Suspicious transactions, flagging for 2FA verification.
   * 🔴 **High Risk** (Probability > 70%): Critical signatures, recommending account freezing/rejection.
6. **Feature Importance Visualization**: Real-time feature impact charting from the Random Forest model.
7. **Model Diagnostics**: Display of confusion matrices, ROC curves, and accuracy comparison tables.
8. **Automated Pipeline Setup**: If trained model files are missing, the system prompts and allows one-click model training directly inside the UI.

---

## 🚀 Tech Stack

* **Language**: Python 3.12+
* **User Interface**: Streamlit (with custom CSS style overrides)
* **Machine Learning**: Scikit-learn (Random Forest, Logistic Regression)
* **Data Processing**: Pandas, NumPy
* **Visualizations**: Plotly, Matplotlib
* **Model Serialization**: Joblib

---

## 📂 Project Structure

```
AI_Financial_Fraud_Detection/
│── app.py                 # Streamlit UI Dashboard
│── train_model.py         # Model training & baseline evaluation pipeline
│── predict.py             # Single and batch inference functions
│── preprocess.py          # Synthetic data generator & scaling pipeline
│── utils.py               # Plotly charts & premium styling configurations
│── model/                 # Serialized machine learning artifacts
│   ├── fraud_model.pkl    # Trained Random Forest classifier
│   ├── preprocessing_pipeline.pkl # Fitted ColumnTransformer pipeline
│   └── model_metrics.json # Pre-computed metrics for instant loading
│── data/                  # Raw dataset directory
│   └── transaction_data.csv
│── requirements.txt       # Dependencies manifest
└── README.md              # Project documentation
```

---

## ⚙️ Installation & Usage

### 1. Clone or download the repository
Ensure you are in the project folder:
```bash
cd AI_Financial_Fraud_Detection
```

### 2. Install Dependencies
Install all required libraries using pip:
```bash
pip install -r requirements.txt
```

### 3. Run the Training Pipeline (Optional)
You can train the model from the CLI to generate serialized artifacts:
```bash
python train_model.py
```
*(Note: If you skip this, the Streamlit app will detect the missing model and guide you to train it using an in-app trigger.)*

### 4. Run the Streamlit Dashboard
Launch the web interface locally:
```bash
streamlit run app.py
```
Once run, copy the Local URL (usually `http://localhost:8501`) into your browser.

---

## 🧠 Machine Learning Details

### Synthetic Data Generation Rules
The synthetic generator crafts realistic transactions incorporating dependencies designed to mimic actual fraud patterns:
* **High Amounts**: Transactions > $5,000 have an increased fraud probability of 40%.
* **Type-Based Risks**: `Transfer` and `Cash Out` transaction types are inherently riskier.
* **Temporal Patterns**: Late-night transactions (11 PM to 5 AM) trigger higher suspicion, especially when combined with high transaction amounts.
* **Merchant Classification**: `Travel` and `Electronics` categories have elevated fraud scores.
* **Customer Profile**: If the account has a `Previous Fraud History`, its risk baseline increases by 50%.

### Model Evaluation Results
* **Random Forest** (Primary Model): Exhibits high Recall and F1-Score, making it excellent at capturing fraud patterns while maintaining a low false-positive rate.
* **Logistic Regression** (Baseline): Offers high interpretability but exhibits lower recall compared to the non-linear boundaries of the Random Forest.
