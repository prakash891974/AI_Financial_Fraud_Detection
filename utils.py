import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

def get_custom_css():
    """
    Returns custom CSS styles to inject into the Streamlit app.
    Creates a premium dark-themed layout with custom metric cards,
    animations, fonts, and clean margins.
    """
    return """
    <style>
        /* Import Outfit or Inter font */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', -apple-system, sans-serif;
        }

        /* Main app styling */
        .stApp {
            background-color: #0f111a;
            color: #e2e8f0;
        }

        /* Header styling */
        h1, h2, h3 {
            font-weight: 700 !important;
            letter-spacing: -0.02em;
        }

        .header-title {
            background: linear-gradient(90deg, #38bdf8 0%, #a855f7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 3rem !important;
            font-weight: 800 !important;
            margin-bottom: 0.5rem;
        }
        
        .header-subtitle {
            color: #94a3b8;
            font-size: 1.15rem;
            margin-bottom: 2rem;
        }

        /* Premium metric cards */
        div[data-testid="stMetricValue"] {
            font-size: 2.2rem !important;
            font-weight: 700 !important;
            color: #f8fafc !important;
        }

        div[data-testid="metric-container"] {
            background: rgba(30, 41, 59, 0.45);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 18px 22px;
            backdrop-filter: blur(10px);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        div[data-testid="metric-container"]:hover {
            transform: translateY(-4px);
            border-color: rgba(168, 85, 247, 0.4);
            box-shadow: 0 8px 30px rgba(168, 85, 247, 0.1);
        }

        /* Custom prediction result card styling */
        .prediction-card {
            background: rgba(30, 41, 59, 0.5);
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 30px;
            margin: 20px 0;
            backdrop-filter: blur(12px);
        }
        
        .risk-badge {
            display: inline-block;
            padding: 6px 16px;
            border-radius: 9999px;
            font-weight: 700;
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        
        .risk-low {
            background-color: rgba(16, 185, 129, 0.15);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        
        .risk-medium {
            background-color: rgba(245, 158, 11, 0.15);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.3);
        }
        
        .risk-high {
            background-color: rgba(239, 68, 68, 0.15);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.3);
        }

        /* Sidebar Styling */
        .css-1d391tw, [data-testid="stSidebar"] {
            background-color: #0b0c13 !important;
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }

        /* Form and input elements */
        div[data-baseweb="select"], div[data-baseweb="input"], .stSlider {
            background-color: rgba(15, 17, 26, 0.7) !important;
            border-radius: 8px;
        }

        /* Tabs customization */
        button[data-baseweb="tab"] {
            font-size: 1.05rem !important;
            font-weight: 600 !important;
            color: #94a3b8 !important;
            transition: all 0.2s;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            color: #38bdf8 !important;
            border-bottom-color: #38bdf8 !important;
        }

        /* Footer credits */
        .footer-text {
            text-align: center;
            color: #64748b;
            font-size: 0.85rem;
            margin-top: 4rem;
            padding-top: 1.5rem;
            border-top: 1px solid rgba(255, 255, 255, 0.05);
        }
    </style>
    """

def plot_feature_importance(feature_importances):
    """
    Plots horizontal bar chart of top feature importances using Plotly.
    """
    df_imp = pd.DataFrame(feature_importances).head(10)
    df_imp = df_imp.sort_values(by="Importance", ascending=True)
    
    fig = go.Figure(go.Bar(
        x=df_imp['Importance'],
        y=df_imp['Feature'],
        orientation='h',
        marker=dict(
            color=df_imp['Importance'],
            colorscale='Purples',
            line=dict(color='rgba(168, 85, 247, 0.6)', width=1)
        )
    ))
    
    fig.update_layout(
        title={
            'text': "<b>Top 10 Most Important Features</b>",
            'y': 0.95, 'x': 0.5, 'xanchor': 'center', 'yanchor': 'top'
        },
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#cbd5e1', family='Outfit, sans-serif'),
        xaxis=dict(
            title="Importance Weight",
            gridcolor='rgba(255, 255, 255, 0.05)',
            zerolinecolor='rgba(255, 255, 255, 0.1)'
        ),
        yaxis=dict(
            gridcolor='rgba(255, 255, 255, 0.05)'
        ),
        margin=dict(l=150, r=20, t=50, b=50),
        height=380
    )
    return fig

def plot_confusion_matrix(cm):
    """
    Plots a Confusion Matrix heatmap using Plotly.
    cm should be a 2x2 list [[TN, FP], [FN, TP]].
    """
    z = np.array(cm)
    x = ['Predicted Legit', 'Predicted Fraud']
    y = ['Actual Legit', 'Actual Fraud']
    
    # Custom hovertext
    hover = [
        [f"True Negatives: {z[0,0]}", f"False Positives: {z[0,1]}"],
        [f"False Negatives: {z[1,0]}", f"True Positives: {z[1,1]}"]
    ]
    
    fig = go.Figure(data=go.Heatmap(
        z=z, x=x, y=y,
        text=[[str(val) for val in row] for row in z],
        texttemplate="%{text}",
        hoverinfo='text',
        hovertext=hover,
        colorscale=[[0, '#1e293b'], [0.5, '#4c1d95'], [1.0, '#38bdf8']],
        showscale=False
    ))
    
    fig.update_layout(
        title={
            'text': "<b>Confusion Matrix</b>",
            'y': 0.95, 'x': 0.5, 'xanchor': 'center', 'yanchor': 'top'
        },
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#cbd5e1', family='Outfit, sans-serif'),
        margin=dict(l=100, r=20, t=60, b=50),
        height=320,
        width=380
    )
    return fig

def plot_roc_curve(fpr, tpr, auc_score):
    """
    Plots the ROC curve with AUC metric.
    """
    fig = go.Figure()
    
    # ROC Curve line
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        name=f'ROC Curve (AUC = {auc_score:.4f})',
        line=dict(color='#a855f7', width=3)
    ))
    
    # Baseline diagonal (random guess)
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='#64748b', width=1.5, dash='dash')
    ))
    
    fig.update_layout(
        title={
            'text': "<b>ROC Curve (Receiver Operating Characteristic)</b>",
            'y': 0.95, 'x': 0.5, 'xanchor': 'center', 'yanchor': 'top'
        },
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#cbd5e1', family='Outfit, sans-serif'),
        xaxis=dict(
            title="False Positive Rate (1 - Specificity)",
            gridcolor='rgba(255, 255, 255, 0.05)',
            zerolinecolor='rgba(255, 255, 255, 0.1)',
            range=[-0.01, 1.01]
        ),
        yaxis=dict(
            title="True Positive Rate (Sensitivity / Recall)",
            gridcolor='rgba(255, 255, 255, 0.05)',
            zerolinecolor='rgba(255, 255, 255, 0.1)',
            range=[-0.01, 1.01]
        ),
        legend=dict(
            yanchor="bottom", y=0.05,
            xanchor="right", x=0.95,
            bgcolor='rgba(15, 17, 26, 0.8)'
        ),
        margin=dict(l=60, r=20, t=60, b=50),
        height=320
    )
    return fig

def plot_distribution_pie(df):
    """
    Plots the transaction class distribution in the dataset.
    """
    counts = df['Label'].value_counts()
    labels = ['Legitimate', 'Fraud']
    values = [counts.get(0, 0), counts.get(1, 0)]
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=.4,
        marker=dict(colors=['#10b981', '#ef4444']),
        textfont=dict(color='#ffffff')
    )])
    
    fig.update_layout(
        title={
            'text': "<b>Dataset Balance</b>",
            'y': 0.95, 'x': 0.5, 'xanchor': 'center', 'yanchor': 'top'
        },
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#cbd5e1', family='Outfit, sans-serif'),
        margin=dict(l=20, r=20, t=60, b=20),
        height=320,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom", y=-0.1,
            xanchor="center", x=0.5
        )
    )
    return fig
