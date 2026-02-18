# model_training.py
# Final Career Guidance Model Training Script

import pandas as pd
import numpy as np
import joblib
import json
import os
import logging

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.metrics import classification_report, accuracy_score

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load the dataset
try:
    df = pd.read_csv("career_guidance_dataset.csv")
    logger.info(f"✅ Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
except FileNotFoundError:
    logger.error("❌ Dataset file not found: career_guidance_dataset.csv")
    raise
except Exception as e:
    logger.error(f"❌ Error loading dataset: {e}")
    raise

# Define input and output columns
categorical_columns = ['q1','q2','q4','q5','q6','q8','q9','q10','q14','q15','q16','q17','q20','q22']
numerical_columns = ['q3','q7','q13_1','q13_2','q13_3','q13_4','q18','q19']
multi_select_columns = ['q11','q21']
output_column = 'career_recommendation'

# Clean and preprocess data
df = df.dropna(subset=[output_column])  # Remove rows with no target
df.fillna('', inplace=True)

for col in numerical_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

X_processed = pd.DataFrame()
encoder_metadata = {}

# One-hot encode categorical columns
for col in categorical_columns:
    df[col] = df[col].astype(str)
    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    transformed = ohe.fit_transform(df[[col]])
    feature_names = [f"{col}_{cat}" for cat in ohe.categories_[0]]
    X_processed[feature_names] = transformed
    encoder_metadata[col] = {
        'categories': ohe.categories_[0].tolist(),
        'feature_names': feature_names
    }

# Add numerical features directly
for col in numerical_columns:
    X_processed[col] = df[col].astype(float)

# Multi-select (multi-label) encoding
for col in multi_select_columns:
    all_values = set()
    for val in df[col]:
        all_values.update(str(val).split('|'))
    all_values = sorted([v.strip() for v in all_values if v.strip()])
    for value in all_values:
        X_processed[f"{col}_{value}"] = df[col].apply(lambda x: 1 if value in str(x).split('|') else 0)
    encoder_metadata[col] = {
        'values': all_values,
        'feature_names': [f"{col}_{v}" for v in all_values]
    }

# Encode target labels
le = LabelEncoder()
y = le.fit_transform(df[output_column])
encoder_metadata['target'] = {'classes': le.classes_.tolist()}

# Optional: Store career descriptions, courses, and resources
if all(col in df.columns for col in ['career_recommendation', 'career_description', 'recommended_courses', 'resource_categories']):
    info = df[['career_recommendation', 'career_description', 'recommended_courses', 'resource_categories']].drop_duplicates()
    encoder_metadata['career_info'] = info.set_index('career_recommendation').to_dict(orient='index')
else:
    encoder_metadata['career_info'] = {}

# Store model column order for input alignment
encoder_metadata['model_columns'] = X_processed.columns.tolist()

# Debug logs
logger.info("🔍 Target Class Distribution:")
logger.info(f"\n{df[output_column].value_counts()}")
logger.info(f"📊 Feature columns generated: {len(X_processed.columns)}")
logger.info(f"📊 Total samples: {len(X_processed)}")

# Train-test split and model training
logger.info("🔧 Splitting data into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42, stratify=y)
logger.info(f"Training set size: {len(X_train)}, Test set size: {len(X_test)}")

logger.info("🔧 Training RandomForest model...")
model = RandomForestClassifier(
    n_estimators=200, 
    random_state=42,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    n_jobs=-1
)
model.fit(X_train, y_train)
logger.info("✅ Model training completed!")

# Evaluate model
logger.info("📊 Evaluating model performance...")
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
logger.info(f"Training accuracy: {train_score:.4f}")
logger.info(f"Test accuracy: {test_score:.4f}")

y_pred = model.predict(X_test)
logger.info("\n📊 Classification Report:")
logger.info(f"\n{classification_report(y_test, y_pred, target_names=le.classes_)}")

# Save model and metadata
logger.info("💾 Saving model and metadata...")
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/career_guidance_model.joblib")
with open("models/encoder_metadata.json", "w") as f:
    json.dump(encoder_metadata, f, indent=2)

logger.info("✅ Model and metadata saved successfully to 'models/' directory.")
logger.info(f"📁 Model file: models/career_guidance_model.joblib")
logger.info(f"📁 Metadata file: models/encoder_metadata.json")
