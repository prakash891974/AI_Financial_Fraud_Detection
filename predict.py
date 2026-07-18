import os
import joblib
import pandas as pd
import numpy as np

# Path configurations
MODEL_PATH = os.path.join("model", "fraud_model.pkl")
PIPELINE_PATH = os.path.join("model", "preprocessing_pipeline.pkl")

def load_artifacts():
    """
    Loads and returns the trained Random Forest model and preprocessor pipeline.
    
    Returns:
    - tuple: (model, pipeline)
    
    Raises:
    - FileNotFoundError: If model files do not exist.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(PIPELINE_PATH):
        raise FileNotFoundError(
            "Trained model artifacts not found! Please run train_model.py first."
        )
        
    model = joblib.load(MODEL_PATH)
    pipeline = joblib.load(PIPELINE_PATH)
    return model, pipeline

def get_risk_level(prob):
    """
    Classifies risk based on prediction probability score.
    
    Parameters:
    - prob (float): Probability of fraud (0.0 to 1.0).
    
    Returns:
    - str: 'Low', 'Medium', or 'High'
    """
    if prob < 0.30:
        return "Low"
    elif prob <= 0.70:
        return "Medium"
    else:
        return "High"

def predict_single(data_dict, model, pipeline):
    """
    Predicts whether a single transaction is fraudulent.
    
    Parameters:
    - data_dict (dict): Dictionary containing the raw transaction features.
    - model: Trained Random Forest model.
    - pipeline: Trained PreprocessPipeline.
    
    Returns:
    - dict: Contains 'prediction' (Legitimate/Fraud), 'probability' (float), 
            'risk_level' (Low/Medium/High), and 'is_fraud' (binary 0/1).
    """
    # Validate features using the preprocessing pipeline's validator
    is_valid, err_msg = pipeline.validate_inputs(data_dict)
    if not is_valid:
        raise ValueError(f"Input validation failed: {err_msg}")
        
    # Convert data_dict values to their expected data types for dataframe safety
    cleaned_dict = {
        'Transaction Amount': float(data_dict['Transaction Amount']),
        'Transaction Type': str(data_dict['Transaction Type']),
        'Customer Age': int(data_dict['Customer Age']),
        'Account Balance': float(data_dict['Account Balance']),
        'Merchant Category': str(data_dict['Merchant Category']),
        'Transaction Time': int(data_dict['Transaction Time']),
        'Device Type': str(data_dict['Device Type']),
        'Location': str(data_dict['Location']),
        'Previous Fraud History': int(data_dict['Previous Fraud History'])
    }
    
    # Run transformation
    df_raw = pd.DataFrame([cleaned_dict])
    df_processed = pipeline.transform(df_raw)
    
    # Run model prediction
    prob = float(model.predict_proba(df_processed)[0, 1])
    is_fraud = int(model.predict(df_processed)[0])
    
    prediction = "Fraud" if is_fraud == 1 else "Legitimate"
    risk_level = get_risk_level(prob)
    
    return {
        'prediction': prediction,
        'probability': prob,
        'risk_level': risk_level,
        'is_fraud': is_fraud
    }

def predict_batch(df, model, pipeline):
    """
    Predicts fraud labels and probabilities for a batch of transactions.
    
    Parameters:
    - df (pd.DataFrame): DataFrame containing raw features.
    - model: Trained Random Forest model.
    - pipeline: Trained PreprocessPipeline.
    
    Returns:
    - pd.DataFrame: original DataFrame with prediction columns appended:
                    ['Fraud Probability', 'Prediction', 'Risk Level']
    """
    # Make a copy to avoid mutating the original df
    df_result = df.copy()
    
    # Required columns check
    required_cols = [
        'Transaction Amount', 'Transaction Type', 'Customer Age', 
        'Account Balance', 'Merchant Category', 'Transaction Time', 
        'Device Type', 'Location', 'Previous Fraud History'
    ]
    
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Batch data is missing required columns: {missing_cols}")
        
    # Preprocess the batch
    df_processed = pipeline.transform(df_result[required_cols])
    
    # Predict probabilities and labels
    probs = model.predict_proba(df_processed)[:, 1]
    preds = model.predict(df_processed)
    
    # Add new prediction columns to results
    df_result['Fraud Probability'] = np.round(probs, 4)
    df_result['Prediction'] = np.where(preds == 1, 'Fraud', 'Legitimate')
    df_result['Risk Level'] = [get_risk_level(p) for p in probs]
    
    return df_result

if __name__ == "__main__":
    # Self-test block when artifacts exist
    try:
        model, pipeline = load_artifacts()
        print("Model and pipeline loaded successfully!")
        
        test_tx = {
            'Transaction Amount': 1500.0,
            'Transaction Type': 'Transfer',
            'Customer Age': 45,
            'Account Balance': 25000.0,
            'Merchant Category': 'Travel',
            'Transaction Time': 3,
            'Device Type': 'Mobile',
            'Location': 'US',
            'Previous Fraud History': 1
        }
        res = predict_single(test_tx, model, pipeline)
        print("Prediction result:", res)
    except FileNotFoundError:
        print("Artifacts not available for testing. Run train_model.py first.")
