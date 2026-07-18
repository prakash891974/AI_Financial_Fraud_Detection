import os
import io
import json
import pandas as pd
import streamlit as st

# Configure page metadata first before other streamlit imports/calls
st.set_page_config(
    page_title="AI Financial Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import local utilities
from utils import (
    get_custom_css, 
    plot_feature_importance, 
    plot_confusion_matrix, 
    plot_roc_curve,
    plot_distribution_pie
)
from predict import load_artifacts, predict_single, predict_batch
from preprocess import generate_synthetic_data

# Inject custom CSS
st.markdown(get_custom_css(), unsafe_allow_html=True)

# ----------------------------------------------------
# Cached Helpers
# ----------------------------------------------------
@st.cache_resource
def get_model_and_pipeline():
    """Loads the model and preprocessing pipeline once and caches them."""
    try:
        model, pipeline = load_artifacts()
        return model, pipeline, None
    except Exception as e:
        return None, None, str(e)

@st.cache_data
def load_metrics_and_data():
    """Loads pre-calculated model metrics and data distribution."""
    metrics_path = os.path.join("model", "model_metrics.json")
    data_path = os.path.join("data", "transaction_data.csv")
    
    metrics = None
    df = None
    
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
            
    if os.path.exists(data_path):
        # Only load a subset if data is extremely large, but 10,000 is fine
        df = pd.read_csv(data_path)
        
    return metrics, df

# ----------------------------------------------------
# Main Dashboard Header
# ----------------------------------------------------
st.markdown('<h1 class="header-title">AI Financial Fraud Detection</h1>', unsafe_allow_html=True)
st.markdown('<p class="header-subtitle">Real-time predictive transaction monitoring dashboard using advanced Machine Learning.</p>', unsafe_allow_html=True)

# Try loading the model and pipeline
model, pipeline, load_error = get_model_and_pipeline()

# If model files are missing, show setup screen
if load_error or model is None or pipeline is None:
    st.warning("⚠️ **Trained Model Artifacts Not Found!**")
    st.info("The application requires a trained Random Forest model and preprocessing pipeline. You can train the model instantly below.")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        num_samples = st.slider("Select dataset size to generate:", 5000, 50000, 10000, step=5000)
        train_btn = st.button("🚀 Train Model Now", use_container_width=True)
        
    if train_btn:
        with st.status("Training machine learning models... (This may take a moment)"):
            try:
                # Import train function inside trigger to avoid circular issues
                from train_model import train_and_evaluate
                
                # Generate data with custom samples
                data_dir = "data"
                data_path = os.path.join(data_dir, "transaction_data.csv")
                os.makedirs(data_dir, exist_ok=True)
                
                df_synth = generate_synthetic_data(num_samples=num_samples, random_seed=42)
                df_synth.to_csv(data_path, index=False)
                
                # Train
                train_and_evaluate(data_path=data_path)
                
                st.success("🎉 Model trained successfully! Reloading artifacts...")
                st.cache_resource.clear()
                st.cache_data.clear()
                st.rerun()
            except Exception as e:
                st.error(f"Error during training: {str(e)}")
    st.stop()

# Load metrics and dataset details
metrics, raw_data = load_metrics_and_data()

# ----------------------------------------------------
# Sidebar Navigation
# ----------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ System Control")
    menu = st.radio(
        "Navigation",
        ["📊 Dashboard Overview", "🔍 Single Prediction", "📁 Batch Prediction"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### ⚙️ Model Details")
    st.write("**Primary Model:** Random Forest Classifier")
    st.write("**Baseline:** Logistic Regression")
    
    if metrics:
        rf_acc = metrics['Random Forest']['Accuracy']
        st.write(f"**RF Accuracy:** {rf_acc:.2%}")
        
    st.markdown("---")
    st.caption("AI/ML B.Tech Portfolio Project")
    st.caption("Created for interviews & resume showcase")

# ----------------------------------------------------
# Navigation Pages
# ----------------------------------------------------

# PAGE 1: Dashboard Overview
if menu == "📊 Dashboard Overview":
    st.header("System Overview & ML Metrics")
    
    if metrics and raw_data is not None:
        # Display aggregate KPI metrics
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        
        with col_m1:
            st.metric(
                label="Total Dataset Size", 
                value=f"{len(raw_data):,}", 
                help="Number of synthetic financial transactions used to train the model."
            )
        with col_m2:
            fraud_rate = raw_data['Label'].mean()
            st.metric(
                label="Fraud Rate", 
                value=f"{fraud_rate:.2%}", 
                help="Proportion of transactions marked as fraudulent."
            )
        with col_m3:
            rf_f1 = metrics['Random Forest']['F1-Score']
            st.metric(
                label="RF Model F1-Score", 
                value=f"{rf_f1:.2%}", 
                help="Harmonic mean of precision and recall for Random Forest model."
            )
        with col_m4:
            rf_auc = metrics['Random Forest']['ROC-AUC']
            st.metric(
                label="ROC-AUC Score", 
                value=f"{rf_auc:.2%}", 
                help="Area Under the ROC Curve. High values indicate strong model discrimination."
            )
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Model Comparison and Feature Importance Tab
        tab_perf, tab_charts = st.tabs(["📈 Model Comparison Metrics", "📊 Visual Diagnostics"])
        
        with tab_perf:
            st.subheader("Model Evaluation Summary (Test Dataset)")
            
            # Format dataframe for display
            summary_records = []
            for model_name, m_dict in metrics.items():
                summary_records.append({
                    "Model Name": model_name,
                    "Accuracy": f"{m_dict['Accuracy']:.2%}",
                    "Precision (Fraud)": f"{m_dict['Precision']:.2%}",
                    "Recall (Fraud)": f"{m_dict['Recall']:.2%}",
                    "F1-Score": f"{m_dict['F1-Score']:.2%}",
                    "ROC-AUC": f"{m_dict['ROC-AUC']:.2%}"
                })
            df_summary = pd.DataFrame(summary_records)
            st.table(df_summary)
            
            st.info(
                "💡 **Insight:** The Random Forest Classifier handles non-linear interactions "
                "between Amount, Time, and merchant categories better than Logistic Regression, "
                "leading to a significantly higher Recall and F1-Score."
            )
            
        with tab_charts:
            st.subheader("Model Performance Visualization")
            
            # Subplots side-by-side
            c1, c2 = st.columns(2)
            with c1:
                # Confusion Matrix
                st.plotly_chart(
                    plot_confusion_matrix(metrics['Random Forest']['Confusion_Matrix']), 
                    use_container_width=True
                )
            with c2:
                # ROC Curve
                st.plotly_chart(
                    plot_roc_curve(
                        metrics['Random Forest']['FPR'],
                        metrics['Random Forest']['TPR'],
                        metrics['Random Forest']['ROC-AUC']
                    ),
                    use_container_width=True
                )
                
            st.markdown("---")
            
            c3, c4 = st.columns([3, 2])
            with c3:
                # Feature Importance
                st.plotly_chart(
                    plot_feature_importance(metrics['Random Forest']['Feature_Importances']),
                    use_container_width=True
                )
            with c4:
                # Dataset Balance Pie
                st.plotly_chart(
                    plot_distribution_pie(raw_data),
                    use_container_width=True
                )
    else:
        st.error("Metrics metadata could not be loaded. Please run the training pipeline.")


# PAGE 2: Single Prediction
elif menu == "🔍 Single Prediction":
    st.header("Predict Single Transaction Risk")
    st.write("Fill in the transaction details below to calculate the real-time fraud probability score.")
    
    # Forms and validation
    with st.form("single_prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            amount = st.number_input("Transaction Amount ($)", min_value=0.0, max_value=1000000.0, value=150.0, step=10.0)
            tx_type = st.selectbox("Transaction Type", ["Transfer", "Cash Out", "Payment", "Debit", "Cash In"])
            customer_age = st.slider("Customer Age", 18, 100, 35)
            
        with col2:
            balance = st.number_input("Account Balance Before Transaction ($)", min_value=0.0, max_value=10000000.0, value=12500.0, step=100.0)
            merchant = st.selectbox("Merchant Category", ["Entertainment", "Food", "Gas", "Grocery", "Electronics", "Travel", "Services"])
            tx_time = st.slider("Transaction Hour (0-23)", 0, 23, 12, help="0 = Midnight, 12 = Noon, 23 = 11 PM")
            
        with col3:
            device = st.selectbox("Device Type", ["Mobile", "Desktop", "Tablet"])
            location = st.selectbox("Transaction Location", ["US", "UK", "India", "Canada", "Germany"])
            prev_fraud = st.selectbox("Previous Fraud History on Account?", ["No", "Yes"])
            
        submit_btn = st.form_submit_button("🛡️ Predict Risk Profile", use_container_width=True)
        
    if submit_btn:
        # Construct raw payload
        prev_fraud_val = 1 if prev_fraud == "Yes" else 0
        
        payload = {
            'Transaction Amount': amount,
            'Transaction Type': tx_type,
            'Customer Age': customer_age,
            'Account Balance': balance,
            'Merchant Category': merchant,
            'Transaction Time': tx_time,
            'Device Type': device,
            'Location': location,
            'Previous Fraud History': prev_fraud_val
        }
        
        # Perform prediction
        try:
            result = predict_single(payload, model, pipeline)
            
            # Map risk level to UI class
            risk_class = ""
            if result['risk_level'] == "Low":
                risk_class = "risk-low"
                status_icon = "🟢"
                message = "This transaction is highly likely to be legitimate. Normal routing applies."
            elif result['risk_level'] == "Medium":
                risk_class = "risk-medium"
                status_icon = "🟡"
                message = "Caution: This transaction shows unusual characteristics. Recommend manual inspection or 2FA challenge."
            else:
                risk_class = "risk-high"
                status_icon = "🔴"
                message = "CRITICAL WARNING: This transaction matches high-risk fraud signatures. Recommend immediate freeze/rejection."
            
            # Styled Card Output
            st.markdown(f"""
            <div class="prediction-card">
                <h3>Prediction Output: <span class="risk-badge {risk_class}">{status_icon} {result['prediction']} ({result['risk_level']} Risk)</span></h3>
                <h4 style="margin: 15px 0 5px 0; color: #94a3b8;">Fraud Probability Score</h4>
                <div style="font-size: 2.5rem; font-weight: 800; color: #f8fafc; margin-bottom: 10px;">
                    {result['probability']:.2%}
                </div>
                <p style="font-size: 1rem; color: #cbd5e1; margin-top: 15px;">{message}</p>
            </div>
            """, unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"An error occurred during prediction: {str(e)}")


# PAGE 3: Batch Prediction
elif menu == "📁 Batch Prediction":
    st.header("Batch CSV Upload Risk Analysis")
    st.write("Upload a CSV file containing transaction records to batch process predictions instantly.")
    
    # Provide layout template for user to see
    st.markdown("### 📥 1. Download Schema Template")
    st.write("Your CSV must contain the following exact feature columns:")
    st.caption("Transaction Amount | Transaction Type | Customer Age | Account Balance | Merchant Category | Transaction Time | Device Type | Location | Previous Fraud History")
    
    # Generate template CSV
    template_df = pd.DataFrame([
        {
            'Transaction Amount': 120.50,
            'Transaction Type': 'Payment',
            'Customer Age': 28,
            'Account Balance': 4500.00,
            'Merchant Category': 'Grocery',
            'Transaction Time': 14,
            'Device Type': 'Mobile',
            'Location': 'US',
            'Previous Fraud History': 0
        },
        {
            'Transaction Amount': 6800.00,
            'Transaction Type': 'Transfer',
            'Customer Age': 54,
            'Account Balance': 150.00,
            'Merchant Category': 'Travel',
            'Transaction Time': 3,
            'Device Type': 'Desktop',
            'Location': 'Germany',
            'Previous Fraud History': 1
        }
    ])
    
    csv_buffer = io.StringIO()
    template_df.to_csv(csv_buffer, index=False)
    csv_bytes = csv_buffer.getvalue().encode('utf-8')
    
    st.download_button(
        label="Download Template CSV Schema",
        data=csv_bytes,
        file_name="fraud_detection_template.csv",
        mime="text/csv"
    )
    
    st.markdown("---")
    
    st.markdown("### 📤 2. Upload Transactions CSV")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    if uploaded_file is not None:
        try:
            # Load user CSV
            input_df = pd.read_csv(uploaded_file)
            
            # Basic validation check
            required_cols = [
                'Transaction Amount', 'Transaction Type', 'Customer Age', 
                'Account Balance', 'Merchant Category', 'Transaction Time', 
                'Device Type', 'Location', 'Previous Fraud History'
            ]
            
            missing_cols = [col for col in required_cols if col not in input_df.columns]
            
            if missing_cols:
                st.error(f"❌ **Schema Error:** The uploaded CSV is missing columns: {missing_cols}")
            else:
                with st.spinner("Processing batch predictions..."):
                    # Process prediction
                    pred_df = predict_batch(input_df, model, pipeline)
                    
                st.success("🎉 Batch prediction completed!")
                
                # Visual summary metrics
                c_tot, c_fraud, c_rate = st.columns(3)
                total_tx = len(pred_df)
                fraud_tx = (pred_df['Prediction'] == 'Fraud').sum()
                avg_prob = pred_df['Fraud Probability'].mean()
                
                with c_tot:
                    st.metric("Total Records Uploaded", f"{total_tx:,}")
                with c_fraud:
                    st.metric("Flagged Fraud Transactions", f"{fraud_tx:,}", delta=f"{fraud_tx/total_tx:.1%} rate", delta_color="inverse")
                with c_rate:
                    st.metric("Average Fraud Probability", f"{avg_prob:.2%}")
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Display subset of results
                st.subheader("Preview Prediction Results (Top 15 Rows)")
                st.dataframe(
                    pred_df.head(15).style.map(
                        lambda val: 'background-color: rgba(239, 68, 68, 0.15); color: #f87171;' if val == 'Fraud' else '',
                        subset=['Prediction']
                    ).map(
                        lambda val: 'background-color: rgba(239, 68, 68, 0.15); color: #f87171;' if val == 'High' 
                        else 'background-color: rgba(245, 158, 11, 0.15); color: #fbbf24;' if val == 'Medium'
                        else 'background-color: rgba(16, 185, 129, 0.15); color: #34d399;',
                        subset=['Risk Level']
                    )
                )
                
                # Download results button
                res_buffer = io.StringIO()
                pred_df.to_csv(res_buffer, index=False)
                res_bytes = res_buffer.getvalue().encode('utf-8')
                
                st.download_button(
                    label="📥 Download Full Predictions CSV",
                    data=res_bytes,
                    file_name="transaction_predictions_output.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
        except Exception as e:
            st.error(f"An error occurred while parsing the uploaded file: {str(e)}")

# ----------------------------------------------------
# Footer
# ----------------------------------------------------
st.markdown(
    '<div class="footer-text">'
    'B.Tech Final Year Capstone Project — AI Financial Fraud Detection System. '
    'Built with Streamlit, Scikit-learn, and Plotly.'
    '</div>', 
    unsafe_allow_html=True
)
