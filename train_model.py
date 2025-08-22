import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib
from pathlib import Path
import os

def load_data(filepath):
    """Load and preprocess the loan data."""
    df = pd.read_csv(filepath)
    
    # Basic preprocessing
    df = df.dropna()
    
    # Convert loan_status to binary (1 for default, 0 for no default)
    # In the dataset, 1 = default, 0 = no default
    df['target'] = df['loan_status']
    
    # Create credit_length_years from cb_person_cred_hist_length (assuming it's in months)
    df['credit_length_years'] = df['cb_person_cred_hist_length'] / 12.0
    
    return df

def create_preprocessor():
    """Create preprocessing pipeline for the model."""
    # Define numeric and categorical features based on the dataset
    numeric_features = [
        'person_age', 'person_income', 'person_emp_length',
        'loan_amnt', 'loan_percent_income', 'cb_person_cred_hist_length',
        'credit_length_years'
    ]
    
    categorical_features = [
        'person_home_ownership', 'loan_intent', 'loan_grade',
        'cb_person_default_on_file'
    ]
    
    # Create preprocessor
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    return preprocessor

def train_model(X, y):
    """Train the XGBoost model."""
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Create model pipeline
    model = Pipeline(steps=[
        ('preprocessor', create_preprocessor()),
        ('classifier', XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            scale_pos_weight=3,  # Handle class imbalance
            use_label_encoder=False,
            eval_metric='logloss'
        ))
    ])
    
    # Train the model
    print("Training model...")
    model.fit(X_train, y_train)
    
    # Evaluate
    print("\nModel evaluation:")
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nROC AUC Score:", roc_auc_score(y_test, y_pred_proba))
    
    # Get feature importance
    feature_importances = model.named_steps['classifier'].feature_importances_
    
    # Get feature names after one-hot encoding
    preprocessor = model.named_steps['preprocessor']
    feature_names = []
    
    # Add numeric feature names
    feature_names.extend(numeric_features)
    
    # Add categorical feature names
    ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_feature_names = []
    for i, feature in enumerate(categorical_features):
        if hasattr(ohe, 'get_feature_names_out'):
            # For newer scikit-learn versions
            names = [f"{feature}_{cat}" for cat in ohe.categories_[i]]
            cat_feature_names.extend(names)
        else:
            # For older versions
            cat_feature_names.extend([f"{feature}_{i}" for i in range(len(ohe.categories_[i]))])
    
    feature_names.extend(cat_feature_names)
    
    # Create feature importance DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importances
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 most important features:")
    print(importance_df.head(10))
    
    return model, X_train, y_train

def save_model(model, preprocessor, output_dir='models'):
    """Save the trained model and preprocessor."""
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save the full pipeline
    joblib.dump(model, os.path.join(output_dir, 'xgboost_model.joblib'))
    
    # Save the preprocessor separately for API use
    joblib.dump(model.named_steps['preprocessor'], 
               os.path.join(output_dir, 'preprocessor.joblib'))

def main():
    # Path to the dataset
    data_path = 'credit_data.csv'  # Updated to use the provided dataset
    
    print("Loading data...")
    df = load_data(data_path)
    
    # Display basic dataset info
    print(f"\nDataset shape: {df.shape}")
    print("\nFirst few rows of the dataset:")
    print(df.head())
    
    # Check class distribution
    print("\nClass distribution:")
    print(df['loan_status'].value_counts(normalize=True))
    
    # Prepare features and target
    X = df.drop(['target', 'loan_status'], axis=1)
    y = df['target']
    
    print("\nTraining model...")
    model, X_train, y_train = train_model(X, y)
    
    print("\nSaving model...")
    save_model(model, model.named_steps['preprocessor'])
    print("Model saved successfully!")

# Define these at the module level for use in feature importance
global numeric_features, categorical_features
numeric_features = [
    'person_age', 'person_income', 'person_emp_length',
    'loan_amnt', 'loan_percent_income', 'cb_person_cred_hist_length',
    'credit_length_years'
]

categorical_features = [
    'person_home_ownership', 'loan_intent', 'loan_grade',
    'cb_person_default_on_file'
]

if __name__ == "__main__":
    main()
