import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def generate_synthetic_data(num_samples=10000, random_seed=42):
    """
    Generates a highly realistic synthetic dataset of financial transactions 
    with built-in correlation patterns to simulate financial fraud.
    
    Parameters:
    - num_samples (int): Number of rows to generate.
    - random_seed (int): Seed for reproducibility.
    
    Returns:
    - pd.DataFrame: The synthetic transaction dataset.
    """
    np.random.seed(random_seed)
    
    # 1. Base Feature Generation
    # Transaction Amount: Log-normal distribution to mimic real spending (mostly small, few large)
    transaction_amount = np.random.lognormal(mean=4.0, sigma=1.2, size=num_samples)
    transaction_amount = np.round(transaction_amount, 2)
    
    # Transaction Type
    tx_types = ['Transfer', 'Cash Out', 'Payment', 'Debit', 'Cash In']
    tx_type_probs = [0.30, 0.35, 0.20, 0.05, 0.10]
    transaction_type = np.random.choice(tx_types, size=num_samples, p=tx_type_probs)
    
    # Customer Age: 18 to 85
    customer_age = np.random.randint(18, 86, size=num_samples)
    
    # Account Balance before transaction: Normal distribution around 15,000, clipped at 0
    account_balance = np.random.normal(loc=15000, scale=12000, size=num_samples)
    account_balance = np.clip(account_balance, 0, None)
    account_balance = np.round(account_balance, 2)
    
    # Merchant Category
    merchant_categories = ['Entertainment', 'Food', 'Gas', 'Grocery', 'Electronics', 'Travel', 'Services']
    merchant_probs = [0.15, 0.25, 0.15, 0.20, 0.10, 0.05, 0.10]
    merchant_category = np.random.choice(merchant_categories, size=num_samples, p=merchant_probs)
    
    # Transaction Time: Hour of the day (0-23)
    # Peak hours: morning/evening. Less active late at night.
    hours = np.arange(24)
    hour_probs = [
        0.015, 0.010, 0.005, 0.005, 0.005, 0.010, # 12am - 5am
        0.030, 0.050, 0.070, 0.080, 0.060, 0.050, # 6am - 11am
        0.050, 0.050, 0.060, 0.070, 0.080, 0.090, # 12pm - 5pm
        0.080, 0.070, 0.050, 0.040, 0.030, 0.020  # 6pm - 11pm
    ]
    # Normalize probabilities
    hour_probs = np.array(hour_probs) / sum(hour_probs)
    transaction_time = np.random.choice(hours, size=num_samples, p=hour_probs)
    
    # Device Type
    devices = ['Mobile', 'Desktop', 'Tablet']
    device_probs = [0.60, 0.30, 0.10]
    device_type = np.random.choice(devices, size=num_samples, p=device_probs)
    
    # Location
    locations = ['US', 'UK', 'India', 'Canada', 'Germany']
    location_probs = [0.40, 0.20, 0.20, 0.10, 0.10]
    location = np.random.choice(locations, size=num_samples, p=location_probs)
    
    # Previous Fraud History: ~3% of customers have a history
    prev_fraud = np.random.choice([0, 1], size=num_samples, p=[0.97, 0.03])
    
    # Build base DataFrame
    df = pd.DataFrame({
        'Transaction Amount': transaction_amount,
        'Transaction Type': transaction_type,
        'Customer Age': customer_age,
        'Account Balance': account_balance,
        'Merchant Category': merchant_category,
        'Transaction Time': transaction_time,
        'Device Type': device_type,
        'Location': location,
        'Previous Fraud History': prev_fraud
    })
    
    # 2. Fraud Label Engineering (Injecting Rules)
    # Calculate a fraud probability score based on rules
    fraud_prob = np.zeros(num_samples)
    
    for i in range(num_samples):
        score = 0.02  # base rate
        
        # Rule 1: High Transaction Amount increases risk
        amt = df.loc[i, 'Transaction Amount']
        if amt > 5000:
            score += 0.40
        elif amt > 1000:
            score += 0.20
        elif amt > 500:
            score += 0.10
            
        # Rule 2: Transaction type is Transfer or Cash Out
        tx_t = df.loc[i, 'Transaction Type']
        if tx_t in ['Transfer', 'Cash Out']:
            score += 0.15
            
        # Rule 3: Late night transactions (11 PM - 5 AM)
        hr = df.loc[i, 'Transaction Time']
        if hr >= 23 or hr <= 5:
            score += 0.20
            # Late night + high amount is extremely suspicious
            if amt > 1000:
                score += 0.30
                
        # Rule 4: High risk merchant categories (Travel, Electronics)
        merch = df.loc[i, 'Merchant Category']
        if merch in ['Travel', 'Electronics']:
            score += 0.15
            if amt > 800:
                score += 0.25
                
        # Rule 5: Previous Fraud History
        if df.loc[i, 'Previous Fraud History'] == 1:
            score += 0.50
            
        # Rule 6: Device and Location combinations
        # Foreign or unusual device patterns
        if df.loc[i, 'Device Type'] == 'Tablet' and df.loc[i, 'Location'] in ['Germany', 'Canada']:
            score += 0.10
            
        # Limit probability between 0 and 1
        fraud_prob[i] = min(max(score, 0.0), 1.0)
        
    # Generate labels based on the custom probabilities
    # This yields realistic fraud cases that our models can learn from
    labels = np.random.binomial(n=1, p=fraud_prob)
    df['Label'] = labels
    
    # Replace labels with user-friendly text for raw data
    # (Legit = 0, Fraud = 1)
    # We will map it to integers in preprocessing
    return df

class PreprocessPipeline:
    """
    Handles preprocessing (scaling numerical features and one-hot encoding 
    categorical features) using scikit-learn transformers. Can be serialized 
    and re-applied to inference data.
    """
    def __init__(self):
        self.num_cols = ['Transaction Amount', 'Customer Age', 'Account Balance', 'Transaction Time']
        self.cat_cols = ['Transaction Type', 'Merchant Category', 'Device Type', 'Location']
        self.passthrough_cols = ['Previous Fraud History']
        self.preprocessor = None
        self.feature_names = None
        
    def fit(self, X):
        """
        Fits the scaler and encoder on the training features.
        """
        # Define the ColumnTransformer
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), self.num_cols),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), self.cat_cols)
            ],
            remainder='passthrough' # Leaves columns like Previous Fraud History as is
        )
        
        # Fit the preprocessor
        self.preprocessor.fit(X)
        
        # Extract feature names after encoding to trace feature importance
        cat_encoder = self.preprocessor.named_transformers_['cat']
        encoded_cat_names = cat_encoder.get_feature_names_out(self.cat_cols).tolist()
        self.feature_names = self.num_cols + encoded_cat_names + self.passthrough_cols
        
        return self
        
    def transform(self, X):
        """
        Transforms the dataset using the pre-fitted preprocessor.
        """
        if self.preprocessor is None:
            raise ValueError("The preprocessing pipeline has not been fitted yet.")
        
        # Convert to DataFrame if it's a dict or series
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        elif isinstance(X, pd.Series):
            X = pd.DataFrame([X])
            
        # Check and ensure columns exist
        all_cols = self.num_cols + self.cat_cols + self.passthrough_cols
        for col in all_cols:
            if col not in X.columns:
                raise ValueError(f"Required column '{col}' is missing from the input data.")
                
        # Reorder columns to match fit layout
        X_ordered = X[all_cols]
        
        transformed_arr = self.preprocessor.transform(X_ordered)
        
        # Return as DataFrame with feature names
        return pd.DataFrame(transformed_arr, columns=self.feature_names)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def validate_inputs(self, data_dict):
        """
        Validates transaction fields for single manual entry to ensure clean inference.
        Returns (is_valid, error_message).
        """
        try:
            # Transaction Amount
            amt = float(data_dict.get('Transaction Amount', 0))
            if amt < 0:
                return False, "Transaction Amount cannot be negative."
            
            # Customer Age
            age = int(data_dict.get('Customer Age', 0))
            if age < 0 or age > 120:
                return False, "Customer Age must be between 0 and 120."
                
            # Account Balance
            bal = float(data_dict.get('Account Balance', 0))
            if bal < 0:
                return False, "Account Balance cannot be negative."
                
            # Transaction Time
            time = int(data_dict.get('Transaction Time', 0))
            if time < 0 or time > 23:
                return False, "Transaction Time must be an hour between 0 and 23."
                
            # Previous Fraud History
            pf = int(data_dict.get('Previous Fraud History', 0))
            if pf not in [0, 1]:
                return False, "Previous Fraud History must be 0 (No) or 1 (Yes)."
                
            # Categorical checks
            if not data_dict.get('Transaction Type'):
                return False, "Transaction Type is required."
            if not data_dict.get('Merchant Category'):
                return False, "Merchant Category is required."
            if not data_dict.get('Device Type'):
                return False, "Device Type is required."
            if not data_dict.get('Location'):
                return False, "Location is required."
                
            return True, ""
        except ValueError as e:
            return False, f"Invalid value format: {str(e)}"
        except Exception as e:
            return False, f"Validation error: {str(e)}"

# Self-test block to verify functionality if executed directly
if __name__ == "__main__":
    print("Generating synthetic transactions...")
    df = generate_synthetic_data(num_samples=100)
    print(f"Generated {len(df)} samples. Fraud rate: {df['Label'].mean():.2%}")
    print("Columns:", df.columns.tolist())
    
    # Check preprocessing
    X = df.drop(columns=['Label'])
    y = df['Label']
    
    pipeline = PreprocessPipeline()
    X_processed = pipeline.fit_transform(X)
    print("Processed shape:", X_processed.shape)
    print("Processed columns:", X_processed.columns.tolist()[:10], "... total features:", len(X_processed.columns))
