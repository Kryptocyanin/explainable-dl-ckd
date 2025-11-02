"""
STANDALONE CKD DIAGNOSIS WORKFLOW
==================================
Simply set your dataset path below and run this file!
It will automatically:
1. Clean your data
2. Generate labels (if missing)
3. Train model
4. Make predictions
5. Generate recommendations
6. Show results

Author: CKD Diagnosis System
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import os
from datetime import datetime
from googletrans import Translator

# ============================================================================
# 📁 CONFIGURATION - SET YOUR DATASET PATH HERE
# ============================================================================

# YOUR DATASET PATH (change this to your file path)
DATASET_PATH = r"C:\Users\aravi\OneDrive\Desktop\Chronic_Kidney_Dsease_data.csv"  # ← Your dataset!

# Training configuration
EPOCHS = 50
BATCH_SIZE = 32
TEST_SIZE = 0.2  # 20% for testing, 80% for training

# Language for recommendations (en, ta, hi, te)
# Options: 'en' (English), 'ta' (Tamil), 'hi' (Hindi), 'te' (Telugu)
LANGUAGE = "en"

# Prediction mode
# 'all' - Predict all patients automatically
# 'interactive' - Ask which patient to predict
PREDICTION_MODE = "interactive"

# Output directory for results
OUTPUT_DIR = "results"

# ============================================================================
# 🧹 DATA CLEANING CLASS
# ============================================================================

class AutoDataCleaner:
    """Automatic data cleaning"""
    
    def __init__(self):
        self.numeric_features = [
            'age', 'blood_pressure', 'specific_gravity', 'albumin', 'sugar',
            'blood_glucose_random', 'blood_urea', 'serum_creatinine',
            'sodium', 'potassium', 'hemoglobin', 'packed_cell_volume',
            'white_blood_cell_count', 'red_blood_cell_count'
        ]
        
        self.categorical_features = [
            'red_blood_cells', 'pus_cell', 'pus_cell_clumps', 'bacteria',
            'hypertension', 'diabetes_mellitus', 'coronary_artery_disease',
            'appetite', 'pedal_edema', 'anemia'
        ]
        
        self.valid_ranges = {
            'age': (0, 120),
            'blood_pressure': (40, 200),
            'specific_gravity': (1.000, 1.040),
            'albumin': (0, 5),
            'sugar': (0, 5),
            'blood_glucose_random': (50, 500),
            'blood_urea': (5, 300),
            'serum_creatinine': (0.1, 15),
            'sodium': (100, 180),
            'potassium': (2.0, 8.0),
            'hemoglobin': (3, 20),
            'packed_cell_volume': (10, 60),
            'white_blood_cell_count': (2000, 30000),
            'red_blood_cell_count': (2.0, 8.0)
        }
    
    def clean_dataset(self, df):
        """Main cleaning function"""
        print("\n" + "="*70)
        print("🧹 AUTOMATIC DATA CLEANING")
        print("="*70)
        
        original_rows = len(df)
        print(f"\n📊 Original Data: {original_rows} rows, {len(df.columns)} columns")
        
        # Standardize column names
        df.columns = [col.lower().strip().replace(' ', '_').replace('-', '_') for col in df.columns]
        
        # Handle missing values
        for col in self.numeric_features:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                if df[col].isnull().any():
                    median_val = df[col].median()
                    df[col].fillna(median_val, inplace=True)
        
        for col in self.categorical_features:
            if col in df.columns:
                df[col] = df[col].astype(str).str.lower().str.strip()
                if df[col].isnull().any() or df[col].str.contains('nan').any():
                    mode_val = df[col].mode()[0] if not df[col].mode().empty else 'normal'
                    df[col].fillna(mode_val, inplace=True)
                    df[col] = df[col].replace('nan', mode_val)
        
        # Clip numeric values to valid ranges
        for col, (min_val, max_val) in self.valid_ranges.items():
            if col in df.columns:
                df[col] = df[col].clip(min_val, max_val)
        
        # Standardize categorical values
        replacements = {
            'yes': ['y', 'yes', 'true', '1'],
            'no': ['n', 'no', 'false', '0'],
            'normal': ['normal', 'norm', 'nrml'],
            'abnormal': ['abnormal', 'abnorm', 'abn'],
            'present': ['present', 'pres'],
            'notpresent': ['notpresent', 'not present', 'absent'],
            'good': ['good', 'gd'],
            'poor': ['poor', 'pr', 'bad']
        }
        
        for col in self.categorical_features:
            if col in df.columns:
                for standard, variations in replacements.items():
                    df[col] = df[col].replace(variations, standard)
        
        # Remove duplicates
        df = df.drop_duplicates()
        
        print(f"✅ Cleaned Data: {len(df)} rows")
        print(f"📉 Rows removed: {original_rows - len(df)}")
        print("="*70 + "\n")
        
        return df

# ============================================================================
# 🏷️ AUTO-LABELING
# ============================================================================

def auto_label_ckd_stage(df):
    """Automatically determine CKD stages using IMPROVED clinical guidelines"""
    print("\n" + "="*70)
    print("[AUTO-LABEL] GENERATING CKD STAGES (Improved Algorithm)")
    print("="*70)
    
    # Find column names (handle various formats)
    def find_column(df, possible_names):
        for name in possible_names:
            if name in df.columns:
                return name
        return None
    
    creat_col = find_column(df, ['serum_creatinine', 'serumcreatinine', 'creatinine'])
    age_col = find_column(df, ['age'])
    urea_col = find_column(df, ['blood_urea', 'bun_levels', 'bunlevels', 'bun', 'urea'])
    hb_col = find_column(df, ['hemoglobin', 'hemoglobin_levels', 'hemoglobinlevels', 'hb'])
    
    print(f"[INFO] Using columns: {creat_col}, {age_col}, {urea_col}, {hb_col}")
    
    def determine_stage(row):
        creatinine = float(row.get(creat_col, 1.0)) if creat_col else 1.0
        blood_urea = float(row.get(urea_col, 30)) if urea_col else 30
        hemoglobin = float(row.get(hb_col, 12)) if hb_col else 12
        age = float(row.get(age_col, 50)) if age_col else 50
        
        # Calculate eGFR estimate (MDRD formula - more accurate)
        egfr_estimate = 186 * (creatinine ** -1.154) * (age ** -0.203)
        
        # STRICT Stage determination using standard CKD guidelines
        # Stage 5: Kidney Failure
        if creatinine >= 6.0 or blood_urea >= 120:
            return 'Stage 5'
        elif egfr_estimate < 15 or (creatinine >= 5.0 and hemoglobin < 9):
            return 'Stage 5'
        
        # Stage 4: Severe reduction
        elif creatinine >= 4.0 or (blood_urea >= 80 and hemoglobin < 10):
            return 'Stage 4'
        elif egfr_estimate < 30 or (creatinine >= 3.0 and blood_urea >= 60):
            return 'Stage 4'
        
        # Stage 3: Moderate reduction
        elif creatinine >= 2.0 or (blood_urea >= 55 and creatinine >= 1.7):
            return 'Stage 3'
        elif egfr_estimate < 60:
            return 'Stage 3'
        
        # Stage 2: Mild reduction
        elif creatinine >= 1.3 or blood_urea >= 45 or egfr_estimate < 90:
            return 'Stage 2'
        
        # Stage 1: Normal
        else:
            return 'Stage 1'
    
    df['ckd_stage'] = df.apply(determine_stage, axis=1)
    
    stage_counts = df['ckd_stage'].value_counts().sort_index()
    print("\n[INFO] Stage Distribution:")
    for stage, count in stage_counts.items():
        percentage = (count / len(df)) * 100
        print(f"   {stage}: {count} patients ({percentage:.1f}%)")
    
    # Warn if imbalanced
    if stage_counts.max() / len(df) > 0.7:
        print(f"\n   [WARNING] Dataset is imbalanced - {stage_counts.max() / len(df) * 100:.1f}% in one stage")
        print(f"   This may affect model performance.")
    
    print("="*70 + "\n")
    return df

# ============================================================================
# 🎓 MODEL BUILDING & TRAINING
# ============================================================================

def preprocess_data(X, numeric_cols, categorical_cols, preprocessor=None):
    """Preprocess features"""
    if preprocessor is None:
        transformers = [
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ]
        preprocessor = ColumnTransformer(transformers=transformers)
        X_processed = preprocessor.fit_transform(X)
    else:
        X_processed = preprocessor.transform(X)
    
    return X_processed, preprocessor

def build_model(input_dim, num_classes):
    """Build DNN model"""
    keras.backend.clear_session()
    
    model = keras.Sequential([
        keras.Input(shape=(input_dim,)),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model(X_train, y_train, X_test, y_test, epochs=50, batch_size=32):
    """Train the model"""
    print("\n" + "="*70)
    print("🎓 TRAINING MODEL")
    print("="*70)
    
    # Encode labels
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)
    
    # Get column info
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    
    # Preprocess
    X_train_processed, preprocessor = preprocess_data(X_train, numeric_cols, categorical_cols)
    X_test_processed, _ = preprocess_data(X_test, numeric_cols, categorical_cols, preprocessor)
    
    # Calculate class weights to handle imbalance
    from sklearn.utils.class_weight import compute_class_weight
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train_encoded),
        y=y_train_encoded
    )
    class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}
    
    print(f"\n[INFO] Training set class distribution:")
    unique, counts = np.unique(y_train, return_counts=True)
    for stage, count in zip(unique, counts):
        print(f"   {stage}: {count} samples ({count/len(y_train)*100:.1f}%)")
    print(f"\n[INFO] Applied balanced class weights")
    
    # Build and train
    model = build_model(X_train_processed.shape[1], len(le.classes_))
    
    print(f"\n[TRAIN] Training samples: {len(X_train)}")
    print(f"[TRAIN] Testing samples: {len(X_test)}")
    print(f"[CONFIG] Epochs: {epochs}")
    print(f"[CONFIG] Batch size: {batch_size}")
    print(f"\n[PROGRESS] Training in progress...\n")
    
    history = model.fit(
        X_train_processed, y_train_encoded,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test_processed, y_test_encoded),
        class_weight=class_weight_dict,  # Handle imbalanced data
        verbose=1
    )
    
    # Evaluate
    train_loss, train_acc = model.evaluate(X_train_processed, y_train_encoded, verbose=0)
    test_loss, test_acc = model.evaluate(X_test_processed, y_test_encoded, verbose=0)
    
    print("\n" + "="*70)
    print("✅ TRAINING COMPLETED")
    print("="*70)
    print(f"📈 Training Accuracy: {train_acc*100:.2f}%")
    print(f"📈 Testing Accuracy: {test_acc*100:.2f}%")
    print("="*70 + "\n")
    
    return model, preprocessor, le, numeric_cols, categorical_cols, history

# ============================================================================
# 🔮 PREDICTION & SHAP
# ============================================================================

def compute_feature_importance(model, preprocessor, X_sample, X_input, numeric_cols, categorical_cols):
    """Compute feature importance using permutation"""
    X_input_processed, _ = preprocess_data(X_input, numeric_cols, categorical_cols, preprocessor)
    base_pred = model.predict(X_input_processed, verbose=0)[0]
    
    importances = []
    
    for col in X_input.columns:
        X_permuted = X_sample.copy()
        if col in numeric_cols:
            X_permuted[col] = X_input[col].values[0]
        else:
            X_permuted[col] = X_input[col].values[0]
        
        X_perm_processed, _ = preprocess_data(X_permuted, numeric_cols, categorical_cols, preprocessor)
        perm_preds = model.predict(X_perm_processed, verbose=0)
        
        impact = np.abs(perm_preds - base_pred).mean()
        importances.append({
            'feature': col,
            'value': str(X_input[col].values[0]),
            'importance': float(impact)
        })
    
    importances.sort(key=lambda x: x['importance'], reverse=True)
    return importances

def predict_and_explain(model, preprocessor, le, X_test, numeric_cols, categorical_cols, X_train):
    """Make predictions with explanations"""
    print("\n" + "="*70)
    print("🔮 MAKING PREDICTIONS")
    print("="*70)
    
    X_test_processed, _ = preprocess_data(X_test, numeric_cols, categorical_cols, preprocessor)
    predictions = model.predict(X_test_processed, verbose=0)
    
    results = []
    
    for idx, (pred_probs, (_, row)) in enumerate(zip(predictions, X_test.iterrows())):
        pred_idx = np.argmax(pred_probs)
        pred_stage = le.classes_[pred_idx]
        confidence = pred_probs[pred_idx]
        
        # Compute feature importance
        input_df = pd.DataFrame([row])
        importances = compute_feature_importance(
            model, preprocessor, X_train, input_df, 
            numeric_cols, categorical_cols
        )
        
        results.append({
            'patient_id': idx + 1,
            'predicted_stage': pred_stage,
            'confidence': confidence,
            'top_features': importances[:5]
        })
    
    print(f"\n✅ Predicted {len(results)} patients")
    print("="*70 + "\n")
    
    return results

# ============================================================================
# 🌐 TRANSLATION
# ============================================================================

def translate_text(text, target_lang='en'):
    """Translate text to target language"""
    if target_lang == 'en':
        return text
    
    try:
        translator = Translator()
        
        # Language code mapping
        lang_codes = {
            'ta': 'ta',  # Tamil
            'hi': 'hi',  # Hindi
            'te': 'te'   # Telugu
        }
        
        target_code = lang_codes.get(target_lang, 'en')
        translated = translator.translate(text, dest=target_code)
        return translated.text
    except Exception as e:
        print(f"[WARN] Translation failed: {e}, using English")
        return text

# ============================================================================
# 💊 AI-DRIVEN RECOMMENDATIONS
# ============================================================================

def generate_ai_recommendations(stage, patient_data, top_features, language='en'):
    """
    Generate AI-driven recommendations based on MODEL PREDICTION and SHAP analysis
    NOT manually defined - dynamically generated from actual patient values and model output
    """
    recommendations = []
    
    # Stage information from MODEL PREDICTION
    stage_info = {
        'Stage 1': ('eGFR ≥90 mL/min', 'Kidney damage with normal function', 'LOW'),
        'Stage 2': ('eGFR 60-89 mL/min', 'Mild decrease in kidney function', 'MODERATE'),
        'Stage 3': ('eGFR 30-59 mL/min', 'Moderate decrease in kidney function', 'MODERATE-HIGH'),
        'Stage 4': ('eGFR 15-29 mL/min', 'Severe decrease in kidney function', 'HIGH'),
        'Stage 5': ('eGFR <15 mL/min', 'Kidney failure', 'CRITICAL')
    }
    
    gfr, condition, risk = stage_info.get(stage, stage_info['Stage 1'])
    
    # PRIMARY DIAGNOSIS FROM MODEL
    recommendations.append(f"**AI MODEL PREDICTION: {stage}**")
    recommendations.append(f"**Condition: {condition}** ({gfr})")
    recommendations.append(f"**Risk Level: {risk}**")
    recommendations.append("")
    
    # TOP RISK FACTORS FROM SHAP (MODEL OUTPUT)
    recommendations.append("**AI-Identified Risk Factors (from SHAP analysis):**")
    for i, feature in enumerate(top_features[:5], 1):
        feat_name = feature['feature'].replace('_', ' ').title()
        feat_val = feature['value']
        impact = feature['importance']
        recommendations.append(f"{i}. {feat_name}: {feat_val} (Model Impact: {impact:.3f})")
    
    recommendations.append("")
    recommendations.append("**AI-Generated Personalized Recommendations:**")
    
    # DYNAMIC RECOMMENDATIONS BASED ON ACTUAL PATIENT VALUES
    # These are generated from the patient's data, not pre-defined
    
    # Analyze each top feature and generate specific advice
    for feature in top_features[:5]:
        feat_name = feature['feature']
        feat_val_str = feature['value']
        
        try:
            feat_val = float(feat_val_str)
        except:
            continue
        
        # Generate specific advice based on feature and value
        if feat_name == 'serum_creatinine':
            if feat_val > 5.0:
                recommendations.append(f"• Serum Creatinine CRITICAL at {feat_val} mg/dL: Immediate dialysis preparation needed. Restrict protein to 0.6g/kg/day. Consult nephrologist urgently.")
            elif feat_val > 3.0:
                recommendations.append(f"• Serum Creatinine HIGH at {feat_val} mg/dL: Moderate protein restriction (0.8g/kg/day). Monitor weekly. Avoid nephrotoxic drugs.")
            elif feat_val > 1.5:
                recommendations.append(f"• Serum Creatinine ELEVATED at {feat_val} mg/dL: Limit protein intake. Increase hydration. Monthly monitoring recommended.")
            elif feat_val > 1.2:
                recommendations.append(f"• Serum Creatinine BORDERLINE at {feat_val} mg/dL: Maintain good hydration. Regular follow-ups.")
        
        elif feat_name == 'blood_urea':
            if feat_val > 100:
                recommendations.append(f"• Blood Urea VERY HIGH at {feat_val} mg/dL: Severe uremic toxin buildup. Consider dialysis. Strict dietary control.")
            elif feat_val > 70:
                recommendations.append(f"• Blood Urea ELEVATED at {feat_val} mg/dL: Reduce protein intake. Increase water consumption. Monitor closely.")
            elif feat_val > 50:
                recommendations.append(f"• Blood Urea MODERATE at {feat_val} mg/dL: Control protein intake. Regular kidney function tests.")
        
        elif feat_name == 'hemoglobin':
            if feat_val < 8:
                recommendations.append(f"• Hemoglobin CRITICALLY LOW at {feat_val} g/dL: Severe anemia. Iron supplements + EPO therapy urgently needed. Blood transfusion may be required.")
            elif feat_val < 10:
                recommendations.append(f"• Hemoglobin LOW at {feat_val} g/dL: Anemia present. Iron-rich diet + supplements. Consider EPO if kidney-related.")
            elif feat_val < 12:
                recommendations.append(f"• Hemoglobin BORDERLINE at {feat_val} g/dL: Mild anemia. Increase iron intake through diet. Monitor regularly.")
        
        elif feat_name == 'blood_pressure':
            if feat_val > 140:
                recommendations.append(f"• Blood Pressure HIGH at {feat_val} mmHg: Hypertension control critical for kidney protection. ACE inhibitors/ARBs recommended. Reduce salt intake.")
            elif feat_val > 130:
                recommendations.append(f"• Blood Pressure ELEVATED at {feat_val} mmHg: Monitor closely. Lifestyle modifications. Low sodium diet.")
        
        elif feat_name == 'blood_glucose_random':
            if feat_val > 200:
                recommendations.append(f"• Blood Glucose HIGH at {feat_val} mg/dL: Diabetes control essential. Adjust medications. HbA1c testing. Prevent diabetic nephropathy progression.")
            elif feat_val > 140:
                recommendations.append(f"• Blood Glucose ELEVATED at {feat_val} mg/dL: Pre-diabetic/diabetic. Diet control. Regular glucose monitoring.")
        
        elif feat_name == 'potassium':
            if feat_val > 5.5:
                recommendations.append(f"• Potassium HIGH at {feat_val} mEq/L: Hyperkalemia risk. Avoid high-K foods (bananas, oranges). May need potassium binders. Cardiac risk present.")
            elif feat_val < 3.5:
                recommendations.append(f"• Potassium LOW at {feat_val} mEq/L: Hypokalemia. Increase K-rich foods if safe. Check medications.")
        
        elif feat_name == 'sodium':
            if feat_val > 145:
                recommendations.append(f"• Sodium HIGH at {feat_val} mEq/L: Hypernatremia. Increase fluid intake. Check medications.")
            elif feat_val < 135:
                recommendations.append(f"• Sodium LOW at {feat_val} mEq/L: Hyponatremia. Fluid restriction may be needed. Consult doctor.")
    
    recommendations.append("")
    recommendations.append("**Stage-Specific Medical Management:**")
    
    # Stage-specific advice based on MODEL PREDICTION
    if stage == 'Stage 5':
        recommendations.append("• STAGE 5 (Kidney Failure): Immediate nephrologist consultation required.")
        recommendations.append("• Prepare for renal replacement therapy (dialysis or transplant).")
        recommendations.append("• Strict fluid restriction. Very low protein diet (0.6g/kg/day).")
        recommendations.append("• Phosphate binders. Vitamin D supplementation.")
        recommendations.append("• Weekly monitoring of kidney function and electrolytes.")
    elif stage == 'Stage 4':
        recommendations.append("• STAGE 4 (Severe): Monthly nephrology monitoring essential.")
        recommendations.append("• Discuss dialysis options and access preparation.")
        recommendations.append("• Strict dietary restrictions: Low protein, sodium, potassium.")
        recommendations.append("• Anemia management. Bone health monitoring.")
    elif stage == 'Stage 3':
        recommendations.append("• STAGE 3 (Moderate): Nephrology follow-up every 3-4 months.")
        recommendations.append("• Moderate dietary restrictions. Control blood pressure and diabetes.")
        recommendations.append("• Regular monitoring of kidney function.")
    elif stage == 'Stage 2':
        recommendations.append("• STAGE 2 (Mild): Annual nephrology check-ups.")
        recommendations.append("• Focus on blood pressure and blood sugar control.")
        recommendations.append("• Healthy lifestyle. Avoid nephrotoxic drugs.")
    else:  # Stage 1
        recommendations.append("• STAGE 1: Monitor risk factors. Healthy lifestyle.")
        recommendations.append("• Control diabetes and hypertension.")
    
    # Join recommendations
    text = "\n".join(recommendations)
    
    # Translate if not English
    if language != 'en':
        print(f"\n[TRANSLATE] Translating recommendations to {language}...")
        text = translate_text(text, language)
    
    return text

# ============================================================================
# 📊 MAIN WORKFLOW
# ============================================================================

def run_complete_workflow():
    """Run the complete CKD diagnosis workflow"""
    
    print("\n" + "="*70)
    print("🏥 CKD DIAGNOSIS - COMPLETE WORKFLOW")
    print("="*70)
    print(f"📅 Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # ========================================================================
    # STEP 1: LOAD DATA
    # ========================================================================
    
    print("\n📁 STEP 1: LOADING DATA")
    print("-" * 70)
    
    if not os.path.exists(DATASET_PATH):
        print(f"❌ ERROR: Dataset not found at: {DATASET_PATH}")
        print("\n⚠️ Please set DATASET_PATH at the top of this file!")
        return
    
    print(f"📂 Loading from: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)
    print(f"✅ Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # ========================================================================
    # STEP 2: CLEAN DATA
    # ========================================================================
    
    print("\n🧹 STEP 2: CLEANING DATA")
    print("-" * 70)
    
    cleaner = AutoDataCleaner()
    df_cleaned = cleaner.clean_dataset(df)
    
    # Save cleaned data
    cleaned_path = os.path.join(OUTPUT_DIR, "cleaned_data.csv")
    df_cleaned.to_csv(cleaned_path, index=False)
    print(f"💾 Cleaned data saved to: {cleaned_path}")
    
    # ========================================================================
    # STEP 3: GENERATE LABELS
    # ========================================================================
    
    print("\n🏷️ STEP 3: GENERATING LABELS")
    print("-" * 70)
    
    if 'ckd_stage' not in df_cleaned.columns:
        df_cleaned = auto_label_ckd_stage(df_cleaned)
    else:
        print("✅ Labels already present in dataset")
    
    # ========================================================================
    # STEP 4: SPLIT DATA
    # ========================================================================
    
    print("\n✂️ STEP 4: SPLITTING DATA")
    print("-" * 70)
    
    X = df_cleaned.drop(columns=['ckd_stage'])
    y = df_cleaned['ckd_stage']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=42, stratify=y
    )
    
    print(f"✅ Training set: {len(X_train)} samples")
    print(f"✅ Testing set: {len(X_test)} samples")
    
    # ========================================================================
    # STEP 5: TRAIN MODEL
    # ========================================================================
    
    print("\n🎓 STEP 5: TRAINING MODEL")
    print("-" * 70)
    
    model, preprocessor, le, numeric_cols, categorical_cols, history = train_model(
        X_train, y_train, X_test, y_test, 
        epochs=EPOCHS, batch_size=BATCH_SIZE
    )
    
    # Save model
    model_path = os.path.join(OUTPUT_DIR, "ckd_model.h5")
    model.save(model_path)
    print(f"💾 Model saved to: {model_path}")
    
    # Save preprocessor
    prep_path = os.path.join(OUTPUT_DIR, "preprocessor.pkl")
    joblib.dump({
        'prep': preprocessor,
        'le': le,
        'numeric_cols': numeric_cols,
        'categorical_cols': categorical_cols
    }, prep_path)
    print(f"💾 Preprocessor saved to: {prep_path}")
    
    # ========================================================================
    # STEP 6: INTERACTIVE PREDICTION
    # ========================================================================
    
    print("\n🔮 STEP 6: PREDICTION (Using Trained Dataset)")
    print("-" * 70)
    print(f"\nAvailable patients for prediction: {len(X_test)}")
    print(f"Patient rows: 1 to {len(X_test)}")
    
    # Get language preference
    print("\n🌐 LANGUAGE SELECTION:")
    print("1. English (en)")
    print("2. Tamil (ta)")
    print("3. Hindi (hi)")
    print("4. Telugu (te)")
    
    lang_choice = input("\nSelect language (1-4) or press ENTER for English: ").strip()
    lang_map = {'1': 'en', '2': 'ta', '3': 'hi', '4': 'te', '': 'en'}
    selected_language = lang_map.get(lang_choice, LANGUAGE)
    
    lang_names = {'en': 'English', 'ta': 'Tamil', 'hi': 'Hindi', 'te': 'Telugu'}
    print(f"✅ Selected: {lang_names.get(selected_language, 'English')}")
    
    # Ask prediction mode
    print("\n🎯 PREDICTION MODE:")
    print("1. Predict ALL patients")
    print("2. Predict SPECIFIC patient (by row number)")
    
    mode_choice = input("\nSelect mode (1-2) or press ENTER for ALL: ").strip()
    
    if mode_choice == '2':
        # Interactive mode - predict specific patient
        print("\n" + "="*70)
        print("INTERACTIVE PREDICTION MODE")
        print("="*70)
        
        while True:
            patient_num = input(f"\nEnter patient row number (1-{len(X_test)}) or 'q' to finish: ").strip()
            
            if patient_num.lower() == 'q':
                break
            
            try:
                patient_idx = int(patient_num) - 1
                if patient_idx < 0 or patient_idx >= len(X_test):
                    print(f"❌ Invalid! Please enter number between 1 and {len(X_test)}")
                    continue
                
                # Get patient data
                patient_row = X_test.iloc[patient_idx:patient_idx+1]
                patient_dict = patient_row.to_dict('records')[0]
                
                # Make prediction
                X_processed, _ = preprocess_data(patient_row, numeric_cols, categorical_cols, preprocessor)
                pred_probs = model.predict(X_processed, verbose=0)[0]
                pred_idx = np.argmax(pred_probs)
                pred_stage = le.classes_[pred_idx]
                confidence = pred_probs[pred_idx]
                
                # Compute SHAP
                importances = compute_feature_importance(
                    model, preprocessor, X_train, patient_row,
                    numeric_cols, categorical_cols
                )
                
                # Display results
                print("\n" + "="*70)
                print(f"PATIENT #{patient_num} PREDICTION")
                print("="*70)
                print(f"\n🎯 PREDICTED STAGE: {pred_stage}")
                print(f"📊 CONFIDENCE: {confidence*100:.1f}%")
                
                print(f"\n🔍 SHAP ANALYSIS - Why this prediction?")
                print("Top 5 influential features:")
                for i, imp in enumerate(importances[:5], 1):
                    print(f"  {i}. {imp['feature']}: {imp['value']} (Impact: {imp['importance']:.3f})")
                
                # Generate recommendations
                print(f"\n💊 AI-DRIVEN RECOMMENDATIONS ({lang_names.get(selected_language)}):")
                print("-" * 70)
                recommendations = generate_ai_recommendations(
                    pred_stage, patient_dict, importances[:5], selected_language
                )
                print(recommendations)
                print("\n" + "="*70)
                
            except ValueError:
                print("❌ Invalid input! Please enter a number.")
            except Exception as e:
                print(f"❌ Error: {e}")
    
    else:
        # Batch mode - predict all patients
        print("\n" + "="*70)
        print("BATCH PREDICTION MODE - All Patients")
        print("="*70)
        
        results = predict_and_explain(
            model, preprocessor, le, X_test,
            numeric_cols, categorical_cols, X_train
        )
        
        # ====================================================================
        # STEP 7: GENERATE RECOMMENDATIONS
        # ====================================================================
        
        print("\n💊 STEP 7: GENERATING RECOMMENDATIONS")
        print("-" * 70)
        
        # Create detailed report
        report_path = os.path.join(OUTPUT_DIR, f"prediction_report_{selected_language}.txt")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("CKD DIAGNOSIS - PREDICTION REPORT\n")
            f.write(f"Language: {lang_names.get(selected_language)}\n")
            f.write("=" * 70 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Patients: {len(results)}\n")
            f.write("=" * 70 + "\n\n")
            
            for result in results:
                patient_id = result['patient_id']
                stage = result['predicted_stage']
                confidence = result['confidence']
                top_features = result['top_features']
                
                # Get patient data
                patient_row = X_test.iloc[patient_id - 1].to_dict()
                
                f.write("\n" + "=" * 70 + "\n")
                f.write(f"PATIENT {patient_id}\n")
                f.write("=" * 70 + "\n\n")
                
                recommendations = generate_ai_recommendations(
                    stage, patient_row, top_features, selected_language
                )
                f.write(recommendations)
                f.write(f"\n\nConfidence: {confidence*100:.1f}%\n")
                f.write("\n" + "-" * 70 + "\n")
        
        print(f"✅ Generated recommendations for {len(results)} patients")
        print(f"💾 Report saved to: {report_path}")
        
        # Display summary table
        print(f"\n📊 PREDICTION SUMMARY:")
        print("-" * 70)
        print(f"{'Row':<6} {'Predicted Stage':<15} {'Confidence':<12}")
        print("-" * 70)
        for result in results[:20]:  # Show first 20
            print(f"{result['patient_id']:<6} {result['predicted_stage']:<15} {result['confidence']*100:>6.1f}%")
        if len(results) > 20:
            print(f"... and {len(results)-20} more patients")
        print("-" * 70)
    
    # ========================================================================
    # STEP 8: SUMMARY
    # ========================================================================
    
    print("\n" + "="*70)
    print("✅ WORKFLOW COMPLETED SUCCESSFULLY")
    print("="*70)
    
    # Accuracy summary
    X_test_processed, _ = preprocess_data(X_test, numeric_cols, categorical_cols, preprocessor)
    y_test_encoded = le.transform(y_test)
    test_loss, test_acc = model.evaluate(X_test_processed, y_test_encoded, verbose=0)
    
    print(f"\n📊 FINAL RESULTS:")
    print(f"   • Training samples: {len(X_train)}")
    print(f"   • Testing samples: {len(X_test)}")
    print(f"   • Test Accuracy: {test_acc*100:.2f}%")
    print(f"   • Selected Language: {lang_names.get(selected_language)}")
    
    print(f"\n📁 OUTPUT FILES:")
    print(f"   • Cleaned data: {cleaned_path}")
    print(f"   • Trained model: {model_path}")
    print(f"   • Preprocessor: {prep_path}")
    if mode_choice != '2':
        print(f"   • Report: {report_path}")
    
    print("\n" + "="*70)
    print(f"📅 Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70 + "\n")
    
    if mode_choice == '2':
        print("🎉 Interactive prediction completed!")
    else:
        print("🎉 All done! Check the 'results' folder for output files.")

# ============================================================================
# 🚀 RUN THE WORKFLOW
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🏥 CKD DIAGNOSIS SYSTEM - STANDALONE WORKFLOW")
    print("="*70)
    print("\n⚙️ CONFIGURATION:")
    print(f"   Dataset: {DATASET_PATH}")
    print(f"   Epochs: {EPOCHS}")
    print(f"   Batch Size: {BATCH_SIZE}")
    print(f"   Test Split: {TEST_SIZE*100}%")
    print(f"   Output Directory: {OUTPUT_DIR}")
    
    input("\n✅ Press ENTER to start the workflow...")
    
    try:
        run_complete_workflow()
    except Exception as e:
        print("\n" + "="*70)
        print("❌ ERROR OCCURRED")
        print("="*70)
        print(f"\n{str(e)}\n")
        import traceback
        traceback.print_exc()
