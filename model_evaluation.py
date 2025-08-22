import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report

# Set page config
st.set_page_config(
    page_title="Model Evaluation",
    page_icon="📊",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {color: #1E3A8A;}
    .metric-box {
        background-color: #F8F9FA;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #1E3A8A;
    }
</style>
""", unsafe_allow_html=True)

def load_model():
    """Load the trained model and preprocessor."""
    try:
        model = joblib.load('models/xgboost_model.joblib')
        return model, None
    except Exception as e:
        return None, str(e)

def load_test_data():
    """Load and preprocess test data."""
    try:
        df = pd.read_csv('credit_data.csv')
        # Preprocess the same way as in train_model.py
        df = df.dropna()
        df['target'] = df['loan_status']
        df['credit_length_years'] = df['cb_person_cred_hist_length'] / 12.0
        
        # Define features and target
        X = df.drop(['loan_status', 'target'], axis=1)
        y = df['target']
        
        return X, y, None
    except Exception as e:
        return None, None, str(e)

def plot_confusion_matrix(y_true, y_pred):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Default', 'Default'],
                yticklabels=['No Default', 'Default'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    return plt.gcf()

def plot_roc_curve(y_true, y_pred_proba):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    return plt.gcf()

def show_model_evaluation():
    """Display model evaluation metrics and visualizations."""
    st.title("📊 Model Evaluation Dashboard")
    
    # Load model and test data
    model, error = load_model()
    
    if error:
        st.error(f"Error loading model: {error}")
        st.info("Please make sure you've trained the model first by running 'python train_model.py'")
        return
    
    X_test, y_test, error = load_test_data()
    if error:
        st.error(f"Error loading test data: {error}")
        return
    
    # Make predictions
    try:
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Model information
        st.header("Model Information")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Model Type", "XGBoost Classifier")
            st.metric("Training Date", "2025-08-22")  # Update this with actual training date if available
        
        with col2:
            st.metric("Number of Features", str(len(X_test.columns)))
            st.metric("Model Version", "1.0.0")
        
        # Display metrics
        st.header("Model Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Accuracy", f"{report['accuracy']:.2f}")
        with col2:
            st.metric("Precision (1)", f"{report['1']['precision']:.2f}")
        with col3:
            st.metric("Recall (1)", f"{report['1']['recall']:.2f}")
        with col4:
            st.metric("F1 Score (1)", f"{report['1']['f1-score']:.2f}")
        
        # Confusion Matrix
        st.subheader("Confusion Matrix")
        fig = plot_confusion_matrix(y_test, y_pred)
        st.pyplot(fig)
        
        # ROC Curve
        st.subheader("ROC Curve")
        fig = plot_roc_curve(y_test, y_pred_proba)
        st.pyplot(fig)
        
        # Feature Importance
        st.header("Feature Importance")
        try:
            feature_importances = model.named_steps['classifier'].feature_importances_
            preprocessor = model.named_steps['preprocessor']
            
            # Feature names (update these based on your actual feature names)
            numeric_features = [
                'person_age', 'person_income', 'person_emp_length',
                'loan_amnt', 'loan_percent_income', 'cb_person_cred_hist_length',
                'credit_length_years'
            ]
            
            categorical_features = [
                'person_home_ownership', 'loan_intent', 'loan_grade',
                'cb_person_default_on_file'
            ]
            
            # Get one-hot encoded feature names
            feature_names = numeric_features.copy()
            
            try:
                ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
                for i, feature in enumerate(categorical_features):
                    if hasattr(ohe, 'get_feature_names_out'):
                        names = [f"{feature}_{cat}" for cat in ohe.categories_[i]]
                        feature_names.extend(names)
                    else:
                        feature_names.extend([f"{feature}_{i}" for i in range(len(ohe.categories_[i]))])
            except Exception as e:
                st.warning(f"Could not extract all feature names: {e}")
                feature_names = [f"feature_{i}" for i in range(len(feature_importances))]
            
            # Create importance dataframe
            importance_df = pd.DataFrame({
                'Feature': feature_names[:len(feature_importances)],
                'Importance': feature_importances
            }).sort_values('Importance', ascending=False)
            
            # Plot top 20 features
            fig, ax = plt.subplots(figsize=(12, 8))
            sns.barplot(x='Importance', y='Feature', 
                       data=importance_df.head(20), 
                       palette='viridis')
            plt.title('Top 20 Most Important Features')
            plt.tight_layout()
            st.pyplot(fig)
            
            # Display full feature importance table
            with st.expander("View All Feature Importances"):
                st.dataframe(importance_df, use_container_width=True)
                
        except Exception as e:
            st.error(f"Error generating feature importance: {e}")
        
        # Data Distribution
        st.header("Data Distribution")
        
        try:
            # Load and display sample data
            df = pd.read_csv('credit_data.csv')
            
            # Class distribution
            st.subheader("Class Distribution (Loan Status)")
            class_dist = df['loan_status'].value_counts()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig, ax = plt.subplots()
                class_dist.plot(kind='pie', autopct='%1.1f%%', 
                              colors=['#4CAF50', '#F44336'],
                              labels=['No Default', 'Default'],
                              ax=ax)
                ax.set_ylabel('')
                st.pyplot(fig)
            
            with col2:
                st.metric("Total Samples", len(df))
                st.metric("Default Rate", f"{class_dist.get(1, 0)/len(df)*100:.1f}%")
                st.metric("Non-Default Rate", f"{class_dist.get(0, 0)/len(df)*100:.1f}%")
            
            # Numeric feature distributions
            st.subheader("Numeric Feature Distributions")
            numeric_cols = [
                'person_age', 'person_income', 'person_emp_length',
                'loan_amnt', 'loan_percent_income', 'cb_person_cred_hist_length'
            ]
            
            for col in numeric_cols:
                if col in df.columns:
                    fig, ax = plt.subplots(figsize=(10, 4))
                    sns.histplot(data=df, x=col, kde=True, bins=30, ax=ax)
                    plt.title(f"Distribution of {col.replace('_', ' ').title()}")
                    st.pyplot(fig)
        
        except Exception as e:
            st.error(f"Error loading data: {e}")
    
    except Exception as e:
        st.error(f"Error during prediction: {e}")
        return

if __name__ == "__main__":
    show_model_evaluation()
