import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

# Import preprocessing logic
from preprocess import generate_synthetic_data, PreprocessPipeline

def train_and_evaluate(data_path="data/transaction_data.csv", model_dir="model"):
    """
    Executes the training pipeline:
    1. Generates and loads synthetic data.
    2. Fits the preprocessing pipeline.
    3. Trains and compares Random Forest and Logistic Regression.
    4. Saves the models, preprocessor, and performance metrics.
    """
    print("=" * 60)
    print("STARTING FINANCIAL FRAUD DETECTION MODEL TRAINING PIPELINE")
    print("=" * 60)
    
    # Ensure directories exist
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    # 1. Dataset generation
    if not os.path.exists(data_path):
        print(f"Dataset not found. Generating 10,000 synthetic transactions...")
        df = generate_synthetic_data(num_samples=10000, random_seed=42)
        df.to_csv(data_path, index=False)
        print(f"Dataset generated and saved to: {data_path}")
    else:
        print(f"Loading existing dataset from: {data_path}")
        df = pd.read_csv(data_path)
        
    print(f"Dataset Dimensions: {df.shape}")
    print(f"Class Distribution: {df['Label'].value_counts(normalize=True).to_dict()}")
    
    # 2. Features and Target split
    X = df.drop(columns=['Label'])
    y = df['Label']
    
    # 3. Fit preprocessing pipeline
    print("Fitting preprocessing pipeline...")
    pipeline = PreprocessPipeline()
    X_processed = pipeline.fit_transform(X)
    
    # 4. Train-Test Split (stratified to handle class imbalance)
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")
    
    # 5. Train Random Forest (Primary Model)
    print("Training Random Forest Classifier (Primary)...")
    rf_model = RandomForestClassifier(
        n_estimators=100, 
        max_depth=12,
        class_weight='balanced', 
        random_state=42, 
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    
    # 6. Train Logistic Regression (Baseline Comparison)
    print("Training Logistic Regression Classifier (Baseline)...")
    lr_model = LogisticRegression(
        max_iter=1000, 
        class_weight='balanced', 
        random_state=42
    )
    lr_model.fit(X_train, y_train)
    
    # 7. Evaluate and Compare Models
    print("Evaluating models...")
    models = {
        'Random Forest': (rf_model, X_test),
        'Logistic Regression': (lr_model, X_test)
    }
    
    metrics_summary = {}
    
    for name, (model, X_t) in models.items():
        y_pred = model.predict(X_t)
        y_prob = model.predict_proba(X_t)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        # Calculate confusion matrix & ROC curve details to save for easy dashboard loading
        cm = confusion_matrix(y_test, y_pred).tolist()
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        
        metrics_summary[name] = {
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1-Score': round(f1, 4),
            'ROC-AUC': round(auc, 4),
            'Confusion_Matrix': cm,
            # Sample down FPR/TPR to limit JSON file size
            'FPR': [round(float(x), 4) for x in fpr[::max(1, len(fpr)//100)]],
            'TPR': [round(float(x), 4) for x in tpr[::max(1, len(tpr)//100)]]
        }
        
        print(f"\n--- {name} Results ---")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"ROC-AUC:   {auc:.4f}")
        
    # 8. Feature Importances for Random Forest
    importances = rf_model.feature_importances_
    feature_names = X_processed.columns.tolist()
    feature_imp_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    metrics_summary['Random Forest']['Feature_Importances'] = feature_imp_df.to_dict(orient='records')
    
    # Save the split labels/predictions for the test dataset so the ROC curves can be drawn perfectly
    # To save space, we just save the final metrics dictionary to a JSON
    metrics_path = os.path.join(model_dir, "model_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics_summary, f, indent=4)
    print(f"Saved evaluation metrics to: {metrics_path}")
    
    # 9. Save artifacts
    model_path = os.path.join(model_dir, "fraud_model.pkl")
    pipeline_path = os.path.join(model_dir, "preprocessing_pipeline.pkl")
    
    joblib.dump(rf_model, model_path)
    joblib.dump(pipeline, pipeline_path)
    
    print(f"Saved Random Forest model to: {model_path}")
    print(f"Saved Preprocessing Pipeline to: {pipeline_path}")
    print("=" * 60)
    print("TRAINING AND ARTIFACT GENERATION COMPLETED SUCCESSFULLY")
    print("=" * 60)

if __name__ == "__main__":
    train_and_evaluate()
