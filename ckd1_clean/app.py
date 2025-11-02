from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from googletrans import Translator
import json
import os
from datetime import datetime
import joblib
from data_cleaner import AutoDataCleaner

app = Flask(__name__)
app.secret_key = 'ckd_diagnosis_secret_key_2024'

# Global variables
MESSAGES_FILE = 'data/messages.json'
MODEL_PATH = 'models/ckd_model.h5'
PREP_PATH = 'models/preprocessor.pkl'
LE_PATH = 'models/label_encoder.pkl'
TRAIN_DATA_PATH = 'data/train_data.pkl'
UPLOAD_FOLDER = 'uploads'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

def auto_label_ckd_stage(df):
    """
    Automatically determine CKD stage using IMPROVED clinical guidelines
    Uses multiple parameters for more accurate staging
    """
    stages = []
    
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
    
    for _, row in df.iterrows():
        try:
            # Safely get values with proper type conversion
            creatinine = float(row[creat_col]) if creat_col and pd.notna(row.get(creat_col)) else 1.0
            age = int(row[age_col]) if age_col and pd.notna(row.get(age_col)) else 50
            blood_urea = float(row[urea_col]) if urea_col and pd.notna(row.get(urea_col)) else 30
            hemoglobin = float(row[hb_col]) if hb_col and pd.notna(row.get(hb_col)) else 12
            
            # Calculate eGFR estimate (MDRD formula approximation)
            # More accurate than simple division
            egfr_estimate = 186 * (creatinine ** -1.154) * (age ** -0.203)
            
            # STRICT Stage determination using standard CKD guidelines
            # Use BOTH eGFR AND clinical markers
            
            # Stage 5: Kidney Failure
            if creatinine >= 6.0 or blood_urea >= 120:
                stage = 'Stage 5'
            elif egfr_estimate < 15 or (creatinine >= 5.0 and hemoglobin < 9):
                stage = 'Stage 5'
            
            # Stage 4: Severe reduction
            elif creatinine >= 4.0 or (blood_urea >= 80 and hemoglobin < 10):
                stage = 'Stage 4'
            elif egfr_estimate < 30 or (creatinine >= 3.0 and blood_urea >= 60):
                stage = 'Stage 4'
            
            # Stage 3: Moderate reduction
            elif creatinine >= 2.0 or (blood_urea >= 55 and creatinine >= 1.7):
                stage = 'Stage 3'
            elif egfr_estimate < 60:
                stage = 'Stage 3'
            
            # Stage 2: Mild reduction
            elif creatinine >= 1.3 or blood_urea >= 45 or egfr_estimate < 90:
                stage = 'Stage 2'
            
            # Stage 1: Normal with kidney damage
            else:
                stage = 'Stage 1'
            
            stages.append(stage)
            
        except Exception as e:
            # If error, use creatinine-only approach
            try:
                creatinine = float(row['serum_creatinine']) if pd.notna(row['serum_creatinine']) else 1.0
                if creatinine >= 5.0:
                    stages.append('Stage 5')
                elif creatinine >= 3.5:
                    stages.append('Stage 4')
                elif creatinine >= 1.5:
                    stages.append('Stage 3')
                elif creatinine >= 1.2:
                    stages.append('Stage 2')
                else:
                    stages.append('Stage 1')
            except:
                stages.append('Stage 3')
    
    df['ckd_stage'] = stages
    return df

# Simplified Preprocessing using sklearn
def preprocess_data(X, numeric_cols, categorical_cols, preprocessor=None):
    """Simple sklearn-based preprocessing"""
    if preprocessor is None:
        # Create new preprocessor
        transformers = [
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ]
        preprocessor = ColumnTransformer(transformers=transformers)
        X_processed = preprocessor.fit_transform(X)
    else:
        # Use existing preprocessor
        X_processed = preprocessor.transform(X)
    
    return X_processed, preprocessor

def build_simple_dnn(input_dim, num_classes):
    """Simple DNN model"""
    # Clear any existing models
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

def compute_feature_importance(model, prep, train_df, instance_df, numeric_cols, categorical_cols):
    """Compute SHAP-like feature importance using permutation"""
    X_processed, _ = preprocess_data(instance_df, numeric_cols, categorical_cols, prep)
    base_pred = model.predict(X_processed, verbose=0)[0]
    base_idx = int(np.argmax(base_pred))
    
    importances = []
    for feat in numeric_cols + categorical_cols:
        if feat not in instance_df.columns: continue
        test_df = instance_df.copy()
        
        # Perturb feature
        if feat in numeric_cols:
            test_df[feat] = train_df[feat].median()
        else:
            mode_val = train_df[feat].mode()[0] if not train_df[feat].mode().empty else 'unknown'
            test_df[feat] = mode_val
        
        X_perturbed, _ = preprocess_data(test_df, numeric_cols, categorical_cols, prep)
        perturbed_pred = model.predict(X_perturbed, verbose=0)[0]
        
        importance = base_pred[base_idx] - perturbed_pred[base_idx]
        val = instance_df[feat].iloc[0]
        importances.append({'feature': feat, 'importance': float(importance), 'value': str(val)})
    
    importances.sort(key=lambda x: abs(x['importance']), reverse=True)
    return importances

def translate_text(text, lang='en'):
    if lang == 'en': return text
    try:
        return Translator().translate(text, dest=lang).text
    except:
        return text

def generate_personalized_recommendations(stage, patient_data, feature_importance, lang='en'):
    """
    Generate AI-driven recommendations based on model's prediction and feature importance
    FULLY AUTOMATED based on training data patterns and SHAP analysis
    """
    # Helper function for translation
    def tr(text):
        if lang != 'en':
            try:
                return translate_text(text, lang)
            except:
                return text
        return text
    
    recommendations = []
    
    # Load training data statistics if available
    training_stats = None
    if os.path.exists(TRAIN_DATA_PATH):
        try:
            train_df = joblib.load(TRAIN_DATA_PATH)
            # Calculate statistics for each stage
            training_stats = {}
            for stage_name in train_df['ckd_stage'].unique():
                stage_data = train_df[train_df['ckd_stage'] == stage_name]
                training_stats[stage_name] = stage_data.describe()
        except:
            pass
    
    # Stage information from the MODEL'S PREDICTION
    stage_info = {
        'Stage 1': ('eGFR ≥90 mL/min', tr('Kidney damage with normal function'), tr('low')),
        'Stage 2': ('eGFR 60-89 mL/min', tr('Mild decrease in kidney function'), tr('moderate')),
        'Stage 3': ('eGFR 30-59 mL/min', tr('Moderate decrease in kidney function'), tr('moderate-high')),
        'Stage 4': ('eGFR 15-29 mL/min', tr('Severe decrease in kidney function'), tr('high')),
        'Stage 5': ('eGFR <15 mL/min', tr('Kidney failure'), tr('critical'))
    }
    
    gfr_range, condition, risk = stage_info.get(stage, stage_info['Stage 1'])
    
    # Primary diagnosis from MODEL PREDICTION
    recommendations.append(tr(f"**AI Model Prediction: {stage}**") + f" - {condition}")
    recommendations.append(tr("**Risk Assessment:**") + f" {risk.upper()}")
    recommendations.append("")
    
    # SHAP-BASED REASONING - Which factors led to this prediction
    recommendations.append(tr("**Why this prediction? Key factors identified by AI:**"))
    recommendations.append("")
    
    # Handle feature_importance as dict or list
    if isinstance(feature_importance, dict):
        # Sort by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)[:7]
        top_factors = [{'feature': f, 'importance': i} for f, i in sorted_features]
    else:
        top_factors = feature_importance[:7]  # Model's top 7 important features
    
    # Show which factors CAUSED this prediction
    positive_factors = []
    negative_factors = []
    
    for factor in top_factors:
        if isinstance(factor, dict):
            feature = factor.get('feature', '')
            impact = factor.get('importance', 0)
            # Get value from patient data
            if feature in patient_data:
                value = patient_data[feature][0] if isinstance(patient_data[feature], list) else patient_data[feature]
            else:
                value = 0
                
            if abs(impact) > 0.01:  # Significant impact
                # Get friendly name
                feature_name = get_feature_friendly_name(feature)
                
                # Determine if pushing toward worse or better stage
                if impact > 0:
                    positive_factors.append((feature_name, value, impact))
                else:
                    negative_factors.append((feature_name, value, abs(impact)))
    
    # Show factors pushing toward worse stages
    if positive_factors:
        recommendations.append(tr("**🔴 Factors indicating kidney problems:**"))
        for i, (name, val, impact) in enumerate(positive_factors[:3], 1):
            try:
                impact_percent = impact * 100
                recommendations.append(tr(f"{i}. {name}: {val:.2f} (Contributing {impact_percent:.1f}% to prediction)"))
            except:
                recommendations.append(tr(f"{i}. {name}: {val} (Contributing {impact*100:.1f}% to prediction)"))
    
    # Show protective factors
    if negative_factors:
        recommendations.append("")
        recommendations.append(tr("**🟢 Protective factors:**"))
        for i, (name, val, impact) in enumerate(negative_factors[:3], 1):
            try:
                impact_percent = impact * 100
                recommendations.append(tr(f"{i}. {name}: {val:.2f} (Protective effect {impact_percent:.1f}%)"))
            except:
                recommendations.append(tr(f"{i}. {name}: {val} (Protective effect {impact*100:.1f}%)"))
    
    recommendations.append("")
    
    # AUTOMATED RECOMMENDATIONS based on feature deviations
    recommendations.append(tr("**AI-Generated Personalized Recommendations:**"))
    
    # Generate recommendations for top impactful features
    personalized_recs = []
    
    # Analyze each important feature
    for factor in top_factors[:5]:
        if isinstance(factor, dict):
            feature = factor.get('feature', '')
            impact = factor.get('importance', 0)
            
            # Skip if low impact
            if abs(impact) < 0.01:
                continue
            
            # Get patient value
            if feature in patient_data:
                patient_value = patient_data[feature][0] if isinstance(patient_data[feature], list) else patient_data[feature]
            else:
                continue
            
            # Generate automated recommendation based on deviation
            if training_stats and stage in training_stats:
                stage_stats = training_stats[stage]
                if feature in stage_stats.columns:
                    # Compare to healthy range for this stage
                    mean_val = stage_stats[feature]['mean']
                    std_val = stage_stats[feature]['std']
                    
                    # Check if patient value deviates significantly
                    try:
                        patient_num = float(patient_value)
                        if patient_num > mean_val + 1.5 * std_val:
                            personalized_recs.append(tr(f"• {feature}: Your value ({patient_num:.2f}) is HIGH compared to typical Stage {stage[-1]} patients. Consider intervention."))
                        elif patient_num < mean_val - 1.5 * std_val:
                            personalized_recs.append(tr(f"• {feature}: Your value ({patient_num:.2f}) is LOW compared to typical Stage {stage[-1]} patients. Monitor closely."))
                    except:
                        pass
    
    if personalized_recs:
        recommendations.extend(personalized_recs[:3])  # Top 3 personalized recommendations
    else:
        recommendations.append(tr("• Continue monitoring key health indicators"))
        recommendations.append(tr("• Follow up with healthcare provider for detailed analysis"))
    
    # Check sodium - handle both list and single values
    sodium_val = patient_data.get('sodium', patient_data.get('serumelectrolytessodium', [140]))
    if isinstance(sodium_val, list):
        sodium = float(sodium_val[0]) if sodium_val else 140
    else:
        sodium = float(sodium_val)
    
    if sodium < 135:
        recommendations.append(tr("• Your sodium is low - consult doctor before restricting salt"))
    else:
        recommendations.append(tr("• Limit sodium to <2,300mg/day (reduce processed foods)"))
    
    # Check potassium - handle both list and single values  
    potassium_val = patient_data.get('potassium', patient_data.get('serumelectrolytespotassium', [4.0]))
    if isinstance(potassium_val, list):
        potassium = float(potassium_val[0]) if potassium_val else 4.0
    else:
        potassium = float(potassium_val)
    
    if stage in ['Stage 3', 'Stage 4', 'Stage 5']:
        if potassium > 5.0:
            recommendations.append(tr("• High potassium - avoid bananas, oranges, tomatoes"))
        else:
            recommendations.append(tr("• Monitor potassium levels regularly"))
    else:
        recommendations.append(tr("• Maintain normal potassium levels (fruits and vegetables OK)"))
    
    recommendations.append("")
    
    # Lifestyle & Medical Management - always show content
    recommendations.append(tr("**Lifestyle & Medical Management:**"))
    
    # Check blood pressure regardless of hypertension status
    bp_val = patient_data.get('blood_pressure', patient_data.get('systolicbp', patient_data.get('diastolicbp', [120])))
    if isinstance(bp_val, list):
        bp = float(bp_val[0]) if bp_val else 120
    else:
        bp = float(bp_val)
    
    if bp > 140:
        recommendations.append(tr("• High blood pressure detected - requires immediate attention"))
        recommendations.append(tr("• Consider DASH diet and reduce sodium intake"))
    elif bp > 120:
        recommendations.append(tr("• Pre-hypertension detected - monitor blood pressure regularly"))
        recommendations.append(tr("• Maintain healthy lifestyle to prevent progression"))
    else:
        recommendations.append(tr("• Blood pressure within normal range - continue monitoring"))
    
    # Check glucose levels
    glucose_val = patient_data.get('blood_glucose_random', patient_data.get('fastingbloodsugar', [100]))
    if isinstance(glucose_val, list):
        glucose = float(glucose_val[0]) if glucose_val else 100
    else:
        glucose = float(glucose_val)
    
    if glucose > 200:
        recommendations.append(tr("• High blood sugar detected - consult endocrinologist"))
        recommendations.append(tr("• Follow diabetic diet and monitor HbA1c"))
    elif glucose > 140:
        recommendations.append(tr("• Pre-diabetic range - lifestyle modification recommended"))
    else:
        recommendations.append(tr("• Blood sugar within normal limits - maintain healthy diet"))
    
    # Check hemoglobin for anemia
    hb_val = patient_data.get('hemoglobin', patient_data.get('hemoglobinlevels', [13]))
    if isinstance(hb_val, list):
        hemoglobin = float(hb_val[0]) if hb_val else 13
    else:
        hemoglobin = float(hb_val)
    
    if hemoglobin < 10:
        recommendations.append(tr("• Anemia detected - consult for iron supplementation"))
        recommendations.append(tr("• Include iron-rich foods in diet"))
    elif hemoglobin < 12:
        recommendations.append(tr("• Mild anemia - monitor hemoglobin levels"))
    else:
        recommendations.append(tr("• Hemoglobin levels normal - maintain balanced nutrition"))
    
    recommendations.append("")
    
    # Follow-up recommendations
    recommendations.append("")
    recommendations.append(tr("**Medical Follow-up:**"))
    follow_up = {
        'Stage 1': tr('Annual checkup with kidney function tests'),
        'Stage 2': tr('Every 6 months monitoring'),
        'Stage 3': tr('Every 3-4 months with nephrologist'),
        'Stage 4': tr('Monthly monitoring, prepare for dialysis options'),
        'Stage 5': tr('Weekly monitoring, immediate dialysis/transplant evaluation')
    }
    recommendations.append(f"• {follow_up.get(stage, follow_up['Stage 1'])}")
    
    # Exercise recommendations
    recommendations.append("")
    recommendations.append(tr("**Exercise Recommendations:**"))
    if stage in ['Stage 1', 'Stage 2']:
        recommendations.append(tr("• Regular moderate exercise 30 minutes/day, 5 days/week"))
        recommendations.append(tr("• Mix cardio and strength training"))
    elif stage == 'Stage 3':
        recommendations.append(tr("• Light to moderate exercise as tolerated"))
        recommendations.append(tr("• Focus on walking and gentle activities"))
    else:
        recommendations.append(tr("• Light exercise only with medical supervision"))
        recommendations.append(tr("• Avoid strenuous activities"))
    
    # Lifestyle Modifications - always show meaningful content
    recommendations.append("")
    recommendations.append(tr("**Lifestyle Modifications:**"))
    
    # General lifestyle recommendations based on stage
    if stage in ['Stage 1', 'Stage 2']:
        recommendations.append(tr("• Maintain healthy weight (BMI 18.5-24.9)"))
        recommendations.append(tr("• Quit smoking if applicable"))
        recommendations.append(tr("• Limit alcohol consumption"))
        recommendations.append(tr("• Stay hydrated (8-10 glasses water daily)"))
    elif stage == 'Stage 3':
        recommendations.append(tr("• Weight management crucial - avoid rapid weight loss"))
        recommendations.append(tr("• Strict smoking cessation required"))
        recommendations.append(tr("• Avoid alcohol completely"))
        recommendations.append(tr("• Monitor fluid intake as advised by doctor"))
    else:  # Stage 4 and 5
        recommendations.append(tr("• Careful weight monitoring required"))
        recommendations.append(tr("• No smoking or alcohol"))
        recommendations.append(tr("• Fluid restriction as per medical advice"))
        recommendations.append(tr("• Stress management through meditation/counseling"))
    
    # Stage-specific immediate actions
    recommendations.append("")
    recommendations.append(tr("**Immediate Actions Required:**"))
    
    if stage == 'Stage 1':
        recommendations.append(tr("• Continue regular health checkups every 6-12 months"))
        recommendations.append(tr("• Focus on preventing progression"))
        recommendations.append(tr("• Exercise 150 minutes per week"))
    
    elif stage == 'Stage 2':
        recommendations.append(tr("• Schedule nephrology consultation"))
        recommendations.append(tr("• Kidney function tests every 6 months"))
        recommendations.append(tr("• Begin kidney-protective medications if prescribed"))
    
    elif stage == 'Stage 3':
        recommendations.append(tr("• IMPORTANT: Regular nephrology follow-up required"))
        recommendations.append(tr("• Kidney function tests every 3-4 months"))
        recommendations.append(tr("• Discuss kidney-protective strategies with doctor"))
        recommendations.append(tr("• Screen for bone disease and cardiovascular risk"))
    
    elif stage == 'Stage 4':
        recommendations.append(tr("• CRITICAL: Prepare for renal replacement therapy"))
        recommendations.append(tr("• Discuss dialysis and transplant options"))
        recommendations.append(tr("• Consider AV fistula placement"))
        recommendations.append(tr("• Monthly nephrology monitoring"))
    
    elif stage == 'Stage 5':
        recommendations.append(tr("• URGENT: Immediate nephrology care required"))
        recommendations.append(tr("• Start dialysis planning or transplant evaluation"))
        recommendations.append(tr("• Strict dietary and fluid restrictions"))
        recommendations.append(tr("• Weekly monitoring may be necessary"))
    
    recommendations.append("")
    recommendations.append(tr("**⚠️ Important: Consult your nephrologist before making any changes to diet or medications.**"))
    
    # All translation is already done via tr() function
    # No need for additional translation at the end
    return recommendations

def get_feature_friendly_name(feature):
    """Get user-friendly name for a feature"""
    feature_descriptions = {
        'serum_creatinine': 'Serum Creatinine',
        'serumcreatinine': 'Serum Creatinine',
        'blood_urea': 'Blood Urea',
        'bun_levels': 'BUN Levels',
        'bunlevels': 'BUN Levels',
        'hemoglobin': 'Hemoglobin',
        'hemoglobinlevels': 'Hemoglobin',
        'blood_pressure': 'Blood Pressure',
        'systolicbp': 'Systolic BP',
        'diastolicbp': 'Diastolic BP',
        'age': 'Age',
        'gfr': 'GFR',
        'proteininurine': 'Protein in Urine',
        'acr': 'ACR',
        'sodium': 'Sodium',
        'potassium': 'Potassium',
        'calcium': 'Calcium',
        'phosphorus': 'Phosphorus',
        'fastingbloodsugar': 'Blood Sugar',
        'hba1c': 'HbA1c',
        'cholesteroltotal': 'Cholesterol',
        'bmi': 'BMI',
        'physicalactivity': 'Physical Activity',
        'dietquality': 'Diet Quality'
    }
    return feature_descriptions.get(feature.lower(), feature.replace('_', ' ').title())

def generate_data_driven_recommendation(feature, value, impact_score, predicted_stage, training_stats=None):
    """
    Generate recommendations based on training data patterns, not hardcoded rules
    """
    # Get friendly name
    friendly_name = get_feature_friendly_name(feature)
    
    # Determine impact direction
    if impact_score > 0.05:
        impact_desc = "significantly increasing risk"
    elif impact_score > 0.02:
        impact_desc = "moderately increasing risk"
    elif impact_score < -0.05:
        impact_desc = "significantly protective"
    elif impact_score < -0.02:
        impact_desc = "moderately protective"
    else:
        impact_desc = "minor impact"
    
    # Generate data-driven recommendation
    try:
        # Try to convert value to numeric for comparison
        numeric_value = float(value)
        
        # Compare with training data if available
        if training_stats and predicted_stage in training_stats:
            stage_data = training_stats[predicted_stage]
            if feature in stage_data.columns:
                percentile_75 = stage_data[feature]['75%']
                percentile_25 = stage_data[feature]['25%']
                
                if numeric_value > percentile_75:
                    action = "requires reduction"
                elif numeric_value < percentile_25:
                    action = "may need improvement"
                else:
                    action = "is within typical range"
                
                return f"{friendly_name} ({value:.1f}) - {impact_desc}. Value {action} based on data patterns."
        
        # Default recommendation without training stats
        return f"{friendly_name} ({value:.1f}) - {impact_desc}. Monitor this parameter closely."
        
    except (ValueError, TypeError):
        # For categorical variables
        return f"{friendly_name} ({value}) - {impact_desc}. Consider discussing with healthcare provider."

def generate_ai_recommendation(feature, value, impact_score, predicted_stage):
    """
    Generate AI-driven recommendation based on:
    - Feature importance from SHAP (model's decision)
    - Actual patient value
    - Predicted CKD stage
    This adapts to YOUR specific values, not generic advice
    """
    
    # Convert value to float if possible
    try:
        num_value = float(value)
        is_numeric = True
    except:
        num_value = 0
        is_numeric = False
    
    # Generate dynamic recommendation based on ACTUAL value and MODEL importance
    if feature == 'serum_creatinine':
        if num_value > 5.0:
            return f"CRITICAL: Serum creatinine {value} mg/dL (Model Impact: {impact_score:.3f}) - Immediate nephrology consultation required, prepare for dialysis"
        elif num_value > 3.0:
            return f"HIGH: Serum creatinine {value} mg/dL (Model Impact: {impact_score:.3f}) - Severe restriction: protein 0.6g/kg/day, monitor weekly"
        elif num_value > 1.5:
            return f"ELEVATED: Serum creatinine {value} mg/dL (Model Impact: {impact_score:.3f}) - Moderate restriction: protein 0.8g/kg/day, monitor monthly"
        else:
            return f"Serum creatinine {value} mg/dL (Model Impact: {impact_score:.3f}) - Maintain current levels with balanced diet"
    
    elif feature == 'blood_urea':
        if num_value > 100:
            return f"CRITICAL: Blood urea {value} mg/dL (Model Impact: {impact_score:.3f}) - Severe kidney impairment, urgent care needed"
        elif num_value > 50:
            return f"HIGH: Blood urea {value} mg/dL (Model Impact: {impact_score:.3f}) - Reduce protein intake, increase hydration (doctor approved)"
        else:
            return f"Blood urea {value} mg/dL (Model Impact: {impact_score:.3f}) - Within acceptable range"
    
    elif feature == 'hemoglobin':
        if num_value < 8:
            return f"SEVERE ANEMIA: Hemoglobin {value} g/dL (Model Impact: {impact_score:.3f}) - Erythropoietin therapy + iron supplements urgently needed"
        elif num_value < 10:
            return f"ANEMIA: Hemoglobin {value} g/dL (Model Impact: {impact_score:.3f}) - Iron supplements, monitor for EPO therapy"
        elif num_value < 12:
            return f"LOW: Hemoglobin {value} g/dL (Model Impact: {impact_score:.3f}) - Increase iron-rich foods, supplements if prescribed"
        else:
            return f"Hemoglobin {value} g/dL (Model Impact: {impact_score:.3f}) - Good level, maintain with balanced nutrition"
    
    elif feature == 'blood_pressure':
        if num_value > 90:
            return f"HYPERTENSION: BP {value} mmHg (Model Impact: {impact_score:.3f}) - URGENT: Target <130/80, increase BP medication dose"
        elif num_value > 80:
            return f"ELEVATED: BP {value} mmHg (Model Impact: {impact_score:.3f}) - Continue medication, reduce salt to <2000mg/day"
        else:
            return f"BP {value} mmHg (Model Impact: {impact_score:.3f}) - Good control, maintain current management"
    
    elif feature == 'blood_glucose_random':
        if num_value > 200:
            return f"UNCONTROLLED DIABETES: Glucose {value} mg/dL (Model Impact: {impact_score:.3f}) - URGENT: Adjust diabetes medication, target HbA1c <7%"
        elif num_value > 140:
            return f"ELEVATED: Glucose {value} mg/dL (Model Impact: {impact_score:.3f}) - Tighten diabetic control, monitor daily"
        else:
            return f"Glucose {value} mg/dL (Model Impact: {impact_score:.3f}) - Good diabetic control"
    
    elif feature == 'potassium':
        if num_value > 5.5:
            return f"HYPERKALEMIA: Potassium {value} mEq/L (Model Impact: {impact_score:.3f}) - DANGEROUS: Avoid bananas, oranges, tomatoes, potatoes immediately"
        elif num_value > 5.0:
            return f"HIGH: Potassium {value} mEq/L (Model Impact: {impact_score:.3f}) - Limit high-potassium foods, take binders if prescribed"
        elif num_value < 3.5:
            return f"LOW: Potassium {value} mEq/L (Model Impact: {impact_score:.3f}) - Include potassium-rich foods in moderation"
        else:
            return f"Potassium {value} mEq/L (Model Impact: {impact_score:.3f}) - Normal range"
    
    elif feature == 'sodium':
        if num_value < 135:
            return f"HYPONATREMIA: Sodium {value} mEq/L (Model Impact: {impact_score:.3f}) - Consult doctor before restricting salt"
        elif num_value > 145:
            return f"HYPERNATREMIA: Sodium {value} mEq/L (Model Impact: {impact_score:.3f}) - Increase fluid intake if permitted"
        else:
            return f"Sodium {value} mEq/L (Model Impact: {impact_score:.3f}) - Normal, maintain salt restriction <2300mg/day"
    
    elif feature == 'age':
        if num_value > 65:
            return f"Age {value} years (Model Impact: {impact_score:.3f}) - Higher risk group, need more frequent monitoring every 3 months"
        else:
            return f"Age {value} years (Model Impact: {impact_score:.3f}) - Standard monitoring protocol"
    
    elif feature == 'hypertension' and value == 'yes':
        return f"Hypertension detected (Model Impact: {impact_score:.3f}) - Blood pressure control is CRITICAL for kidney protection"
    
    elif feature == 'diabetes_mellitus' and value == 'yes':
        return f"Diabetes detected (Model Impact: {impact_score:.3f}) - Glycemic control prevents 50% of kidney decline"
    
    elif feature == 'anemia' and value == 'yes':
        return f"Anemia present (Model Impact: {impact_score:.3f}) - Common in {predicted_stage}, needs active management"
    
    elif feature == 'pedal_edema' and value == 'yes':
        return f"Edema detected (Model Impact: {impact_score:.3f}) - Fluid restriction needed, elevate legs, possible diuretics"
    
    elif feature == 'appetite' and value == 'poor':
        return f"Poor appetite (Model Impact: {impact_score:.3f}) - Small frequent meals, nutritionist consultation needed"
    
    else:
        # Generic for any other feature
        return f"{feature}: {value} (Model Impact: {impact_score:.3f}) - Monitor this parameter closely"

# Message handling
def load_messages():
    if os.path.exists(MESSAGES_FILE):
        with open(MESSAGES_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_messages(messages):
    os.makedirs('data', exist_ok=True)
    with open(MESSAGES_FILE, 'w') as f:
        json.dump(messages, f, indent=2)

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user_type = request.form.get('user_type')
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username and password:
            session['logged_in'] = True
            session['user_type'] = user_type
            session['username'] = username
            
            if user_type == 'patient':
                return redirect(url_for('patient_dashboard'))
            else:
                return redirect(url_for('doctor_dashboard'))
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/patient/dashboard')
def patient_dashboard():
    if not session.get('logged_in') or session.get('user_type') != 'patient':
        return redirect(url_for('login'))
    return render_template('patient_dashboard.html', username=session.get('username'))

@app.route('/patient/train', methods=['GET', 'POST'])
def patient_train():
    if not session.get('logged_in') or session.get('user_type') != 'patient':
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        try:
            import traceback
            # Check if file is uploaded
            if 'training_file' not in request.files:
                return jsonify({'success': False, 'error': 'No file uploaded'})
            
            file = request.files['training_file']
            if file.filename == '':
                return jsonify({'success': False, 'error': 'No file selected'})
            
            if not file.filename.endswith('.csv'):
                return jsonify({'success': False, 'error': 'Only CSV files allowed'})
            
            # Get epochs from form
            epochs = int(request.form.get('epochs', 50))
            batch_size = int(request.form.get('batch_size', 32))
            
            # Read CSV file
            train_df = pd.read_csv(file)
            
            print("\n" + "="*70)
            print("AUTOMATIC DATA CLEANING ENABLED")
            print("="*70)
            
            # AUTOMATIC DATA CLEANING
            cleaner = AutoDataCleaner()
            train_df = cleaner.clean_dataset(train_df, is_training=True)
            
            # Check if ckd_stage exists after cleaning, if not, auto-generate it
            auto_labeled = False
            if 'ckd_stage' not in train_df.columns:
                print("\n[AUTO-LABEL] Generating CKD stages based on clinical thresholds...")
                train_df = auto_label_ckd_stage(train_df)
                auto_labeled = True
                print("   [SUCCESS] Stages auto-generated successfully")
            
            # Save training data for later use
            os.makedirs('data', exist_ok=True)
            joblib.dump(train_df, TRAIN_DATA_PATH)
            
            X = train_df.drop(columns=['ckd_stage'])
            y = train_df['ckd_stage']
            
            numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
            
            # Encode labels
            le = LabelEncoder()
            y_encoded = le.fit_transform(y)
            
            # Preprocess features
            X_processed, prep = preprocess_data(X, numeric_cols, categorical_cols)
            
            # Calculate class weights to handle imbalance
            from sklearn.utils.class_weight import compute_class_weight
            class_weights = compute_class_weight(
                class_weight='balanced',
                classes=np.unique(y_encoded),
                y=y_encoded
            )
            class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}
            
            print(f"\n[INFO] Class distribution:")
            unique, counts = np.unique(y, return_counts=True)
            for stage, count in zip(unique, counts):
                print(f"   {stage}: {count} samples ({count/len(y)*100:.1f}%)")
            print(f"\n[INFO] Applied class weights to handle imbalance")
            
            # Build and train model
            model = build_simple_dnn(X_processed.shape[1], len(le.classes_))
            
            print(f"\n[TRAIN] Training with {len(train_df)} samples, {epochs} epochs...")
            history = model.fit(
                X_processed, y_encoded,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=0.2,
                class_weight=class_weight_dict,  # Handle imbalanced data
                verbose=1  # Show progress
            )
            print("[SUCCESS] Training complete!")
            
            os.makedirs('models', exist_ok=True)
            model.save(MODEL_PATH)
            # Save preprocessor and column names together
            joblib.dump({'prep': prep, 'numeric_cols': numeric_cols, 'categorical_cols': categorical_cols}, PREP_PATH)
            joblib.dump(le, LE_PATH)
            
            response = {
                'success': True,
                'samples': len(train_df),
                'epochs': epochs,
                'accuracy': float(history.history['accuracy'][-1]),
                'val_accuracy': float(history.history['val_accuracy'][-1]),
                'auto_labeled': auto_labeled
            }
            
            if auto_labeled:
                # Count stages that were assigned
                stage_counts = train_df['ckd_stage'].value_counts().to_dict()
                response['stage_distribution'] = stage_counts
                response['message'] = 'Stages automatically determined based on creatinine, blood urea, and hemoglobin levels'
            
            return jsonify(response)
        
        except Exception as e:
            error_trace = traceback.format_exc()
            print(f"Training Error: {error_trace}")
            return jsonify({'success': False, 'error': f"{str(e)}\n\nFull trace:\n{error_trace}"})
    
    return render_template('train.html')

@app.route('/patient/predict', methods=['GET', 'POST'])
def patient_predict():
    if not session.get('logged_in') or session.get('user_type') != 'patient':
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        try:
            import traceback
            model = keras.models.load_model(MODEL_PATH)
            prep_data = joblib.load(PREP_PATH)
            prep = prep_data['prep']
            numeric_cols = prep_data['numeric_cols']
            categorical_cols = prep_data['categorical_cols']
            le = joblib.load(LE_PATH)
            
            # Check if CSV file uploaded for batch prediction
            if 'test_file' in request.files and request.files['test_file'].filename != '':
                file = request.files['test_file']
                test_df = pd.read_csv(file)
                
                # Get language
                lang = request.form.get('language', 'en')
                
                # Check if specific patient IDs/rows are requested
                patient_ids = request.form.get('patient_ids', '').strip()
                
                # AUTOMATIC DATA CLEANING for test data
                print("\n[CLEAN] Cleaning test data...")
                cleaner = AutoDataCleaner()
                test_df = cleaner.clean_dataset(test_df, is_training=False)
                
                # Filter for specific patients if requested
                original_indices = list(range(len(test_df)))
                if patient_ids:
                    try:
                        # Parse patient IDs (comma-separated or range like "1-5")
                        selected_indices = []
                        parts = patient_ids.split(',')
                        for part in parts:
                            part = part.strip()
                            if '-' in part:
                                # Range like "1-5"
                                start, end = part.split('-')
                                selected_indices.extend(range(int(start)-1, int(end)))
                            else:
                                # Single ID
                                selected_indices.append(int(part)-1)
                        
                        # Filter dataframe
                        selected_indices = [idx for idx in selected_indices if 0 <= idx < len(test_df)]
                        if selected_indices:
                            test_df = test_df.iloc[selected_indices].reset_index(drop=True)
                            original_indices = selected_indices
                            print(f"[INFO] Predicting for {len(selected_indices)} selected patients")
                    except Exception as e:
                        print(f"[WARN] Error parsing patient IDs: {e}, predicting all")
                
                # Make predictions
                if 'ckd_stage' in test_df.columns:
                    X_test = test_df.drop(columns=['ckd_stage'])
                    actual_stages = test_df['ckd_stage'].tolist()
                else:
                    X_test = test_df
                    actual_stages = None
                
                X_test_processed, _ = preprocess_data(X_test, numeric_cols, categorical_cols, prep)
                predictions = model.predict(X_test_processed, verbose=0)
                pred_indices = np.argmax(predictions, axis=1)
                pred_stages = le.inverse_transform(pred_indices).tolist()
                confidences = [float(predictions[i][pred_indices[i]]) for i in range(len(predictions))]
                
                # Get detailed predictions with reasoning
                results = []
                for i in range(len(pred_stages)):
                    patient_row = X_test.iloc[i:i+1]
                    
                    # Compute SHAP for this patient
                    if os.path.exists(TRAIN_DATA_PATH):
                        train_df = joblib.load(TRAIN_DATA_PATH)
                        X_train = train_df.drop(columns=['ckd_stage'])
                        importances = compute_feature_importance(model, prep, X_train, patient_row, numeric_cols, categorical_cols)
                        top_features = importances[:5]
                    else:
                        top_features = []
                    
                    # Generate recommendations for this patient
                    patient_data_dict = patient_row.iloc[0].to_dict()
                    feature_importance_dict = {f['feature']: f['importance'] for f in top_features} if top_features else {}
                    recommendations = generate_personalized_recommendations(
                        pred_stages[i],
                        patient_data_dict,
                        feature_importance_dict,
                        lang
                    )
                    
                    result = {
                        'row': original_indices[i] + 1,  # 1-indexed for display
                        'stage': pred_stages[i],
                        'confidence': confidences[i],
                        'top_features': top_features,
                        'recommendations': recommendations
                    }
                    if actual_stages:
                        result['actual'] = actual_stages[i]
                        result['correct'] = pred_stages[i] == actual_stages[i]
                    results.append(result)
                
                accuracy = sum(r.get('correct', False) for r in results) / len(results) if actual_stages else None
                
                return jsonify({
                    'success': True,
                    'batch': True,
                    'results': results,
                    'accuracy': accuracy,
                    'total_patients': len(results)
                })
            
            # Manual entry prediction
            else:
                # Get all expected columns from the preprocessor
                expected_cols = numeric_cols + categorical_cols
                
                # Create base input data with defaults
                input_data = {}
                
                # Default values for all expected columns
                default_values = {
                    # Demographics
                    'patientid': [0],
                    'age': [50],
                    'gender': ['male'],
                    'ethnicity': ['asian'],
                    'socioeconomicstatus': ['medium'],
                    'educationlevel': ['high school'],
                    'bmi': [25.0],
                    'smoking': ['never'],
                    'alcoholconsumption': ['never'],
                    'physicalactivity': ['moderate'],
                    'dietquality': ['good'],
                    'sleepquality': ['good'],
                    
                    # Family history
                    'familyhistorykidneydisease': ['no'],
                    'familyhistoryhypertension': ['no'],
                    'familyhistorydiabetes': ['no'],
                    'previousacutekidneyinjury': ['no'],
                    'urinarytractinfections': ['no'],
                    
                    # Vitals
                    'systolicbp': [120],
                    'diastolicbp': [80],
                    'blood_pressure': [80],
                    
                    # Blood tests
                    'fastingbloodsugar': [100],
                    'hba1c': [5.5],
                    'serumcreatinine': [1.0],
                    'serum_creatinine': [1.0],
                    'bunlevels': [20],
                    'blood_urea': [20],
                    'gfr': [90],
                    'proteininurine': [0],
                    'acr': [30],
                    
                    # Electrolytes
                    'serumelectrolytessodium': [140],
                    'sodium': [140],
                    'serumelectrolytespotassium': [4.0],
                    'potassium': [4.0],
                    'serumelectrolytescalcium': [9.5],
                    'calcium': [9.5],
                    'serumelectrolytesphosphorus': [3.5],
                    'phosphorus': [3.5],
                    
                    # Blood counts
                    'hemoglobinlevels': [13],
                    'hemoglobin': [13],
                    'packed_cell_volume': [40],
                    'white_blood_cell_count': [8000],
                    'red_blood_cell_count': [4.5],
                    
                    # Cholesterol
                    'cholesteroltotal': [180],
                    'cholesterolldl': [100],
                    'cholesterolhdl': [50],
                    'cholesteroltriglycerides': [150],
                    
                    # Medications
                    'aceinhibitors': ['no'],
                    'diuretics': ['no'],
                    'nsaidsuse': ['no'],
                    'statins': ['no'],
                    'antidiabeticmedications': ['no'],
                    
                    # Symptoms
                    'edema': ['no'],
                    'fatiguelevels': ['low'],
                    'nauseavomiting': ['no'],
                    'musclecramps': ['no'],
                    'itching': ['no'],
                    'appetite': ['good'],
                    'pedal_edema': ['no'],
                    'anemia': ['no'],
                    
                    # Urine tests
                    'specific_gravity': [1.020],
                    'albumin': [0],
                    'sugar': [0],
                    'red_blood_cells': ['normal'],
                    'pus_cell': ['normal'],
                    'pus_cell_clumps': ['notpresent'],
                    'bacteria': ['notpresent'],
                    
                    # Others
                    'qualityoflifescore': [7],
                    'heavymetalsexposure': ['no'],
                    'occupationalexposurechemicals': ['no'],
                    'waterquality': ['good'],
                    'medicalcheckupsfrequency': ['yearly'],
                    'medicationadherence': ['high'],
                    'healthliteracy': ['high'],
                    'diagnosis': [0],
                    'doctorincharge': ['Dr. Smith'],
                    'hypertension': ['no'],
                    'diabetes_mellitus': ['no'],
                    'coronary_artery_disease': ['no']
                }
                
                # Apply defaults first - separate numeric and categorical
                for col in numeric_cols:
                    if col in default_values:
                        # Ensure numeric values for numeric columns
                        val = default_values[col]
                        if isinstance(val[0], str):
                            input_data[col] = [0.0]  # Default numeric
                        else:
                            input_data[col] = val
                    else:
                        input_data[col] = [0.0]  # Default for missing numeric
                
                for col in categorical_cols:
                    if col in default_values:
                        # Ensure string values for categorical columns
                        val = default_values[col]
                        if not isinstance(val[0], str):
                            input_data[col] = ['normal']  # Default categorical
                        else:
                            input_data[col] = val
                    else:
                        input_data[col] = ['normal']  # Default for missing categorical
                
                # Now override with actual form values
                for key in request.form:
                    if key not in ['language', 'test_file']:
                        val = request.form[key]
                        # Map form keys to expected column names
                        mapped_key = key.lower().replace(' ', '_').replace('-', '_')
                        
                        # Handle various naming conventions
                        if mapped_key in expected_cols:
                            col_to_use = mapped_key
                        elif key in expected_cols:
                            col_to_use = key
                        else:
                            # Try to find a matching column
                            col_to_use = None
                            for col in expected_cols:
                                if col.lower() == mapped_key or col.replace('_', '') == mapped_key.replace('_', ''):
                                    col_to_use = col
                                    break
                        
                        if col_to_use:
                            # Check if it's numeric or categorical column
                            if col_to_use in numeric_cols:
                                try:
                                    input_data[col_to_use] = [float(val)]
                                except:
                                    input_data[col_to_use] = [0.0]  # Default if can't convert
                            else:  # categorical
                                input_data[col_to_use] = [str(val)]
                
                input_df = pd.DataFrame(input_data)
                
                # Ensure all expected columns are present with correct types
                for col in numeric_cols:
                    if col not in input_df.columns:
                        input_df[col] = [0.0]
                for col in categorical_cols:
                    if col not in input_df.columns:
                        input_df[col] = ['normal']
                
                # Predict
                X_processed, _ = preprocess_data(input_df[expected_cols], numeric_cols, categorical_cols, prep)
                predictions = model.predict(X_processed, verbose=0)
                pred_idx = int(np.argmax(predictions[0]))
                pred_stage = le.classes_[pred_idx]
                confidence = float(predictions[0][pred_idx])
                
                # Compute feature importance
                if os.path.exists(TRAIN_DATA_PATH):
                    train_df = joblib.load(TRAIN_DATA_PATH)
                    X_train = train_df.drop(columns=['ckd_stage'])
                    importances = compute_feature_importance(model, prep, X_train, input_df, numeric_cols, categorical_cols)
                else:
                    importances = []
                
                # Get language
                lang = request.form.get('language', 'en')
                
                # Generate personalized recommendations based on patient's actual values
                # Pass feature importance as dict
                feature_importance_dict = {f['feature']: f['importance'] for f in importances}
                recommendations = generate_personalized_recommendations(
                    pred_stage, 
                    input_data, 
                    feature_importance_dict, 
                    lang
                )
                
                return jsonify({
                    'success': True,
                    'batch': False,
                    'stage': pred_stage,
                    'confidence': confidence,
                    'importances': importances[:10],
                    'recommendations': recommendations
                })
        
        except Exception as e:
            error_trace = traceback.format_exc()
            print(f"Prediction Error: {error_trace}")
            return jsonify({'success': False, 'error': f"{str(e)}\n\nFull trace:\n{error_trace}"})
    
    # Check if model exists
    model_exists = os.path.exists(MODEL_PATH)
    
    return render_template('predict.html', model_exists=model_exists)

@app.route('/patient/messages', methods=['GET', 'POST'])
def patient_messages():
    if not session.get('logged_in') or session.get('user_type') != 'patient':
        return redirect(url_for('login'))
    
    username = session.get('username')
    messages = load_messages()
    
    if request.method == 'POST':
        message = request.form.get('message')
        if message:
            if username not in messages:
                messages[username] = []
            
            messages[username].append({
                'sender': 'patient',
                'message': message,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            })
            save_messages(messages)
            return redirect(url_for('patient_messages'))
    
    user_messages = messages.get(username, [])
    return render_template('patient_messages.html', messages=user_messages)

@app.route('/doctor/dashboard')
def doctor_dashboard():
    if not session.get('logged_in') or session.get('user_type') != 'doctor':
        return redirect(url_for('login'))
    return render_template('doctor_dashboard.html', username=session.get('username'))

@app.route('/doctor/messages', methods=['GET', 'POST'])
def doctor_messages():
    if not session.get('logged_in') or session.get('user_type') != 'doctor':
        return redirect(url_for('login'))
    
    messages = load_messages()
    
    if request.method == 'POST':
        patient_id = request.form.get('patient_id')
        reply = request.form.get('reply')
        
        if patient_id and reply and patient_id in messages:
            messages[patient_id].append({
                'sender': 'doctor',
                'message': reply,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            })
            save_messages(messages)
            return redirect(url_for('doctor_messages'))
    
    return render_template('doctor_messages.html', messages=messages)

if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    # Disable auto-reload to prevent crashes
    app.run(debug=False, host='0.0.0.0', port=8080, use_reloader=False)
