"""
Diagnostic Script - Check Your Dataset and Predictions
========================================================
This will help identify why you're getting Stage 1 predictions with zero SHAP values
"""

import pandas as pd
import numpy as np
import os

print("="*70)
print("CKD DATASET DIAGNOSTIC TOOL")
print("="*70)

# Check original dataset
dataset_path = r"C:\Users\aravi\OneDrive\Desktop\Chronic_Kidney_Dsease_data.csv"

print(f"\n[CHECK] ORIGINAL DATASET")
print(f"Path: {dataset_path}")

if os.path.exists(dataset_path):
    df = pd.read_csv(dataset_path)
    print(f"[OK] File found!")
    print(f"\n[INFO] DATASET INFO:")
    print(f"   Rows: {len(df)}")
    print(f"   Columns: {len(df.columns)}")
    
    print(f"\n[INFO] COLUMNS:")
    for col in df.columns:
        print(f"   - {col}")
    
    # Check key columns
    key_cols = ['serum_creatinine', 'blood_urea', 'hemoglobin', 'age']
    
    print(f"\n[INFO] KEY COLUMN STATISTICS:")
    for col in key_cols:
        col_lower = col.lower().replace(' ', '_').replace('-', '_')
        # Try different column name variations
        found = False
        for df_col in df.columns:
            if col_lower in df_col.lower().replace(' ', '_').replace('-', '_'):
                print(f"\n   {col}:")
                print(f"      Column name in CSV: {df_col}")
                print(f"      Min: {df[df_col].min()}")
                print(f"      Max: {df[df_col].max()}")
                print(f"      Mean: {df[df_col].mean():.2f}")
                print(f"      Missing: {df[df_col].isnull().sum()}")
                
                # Sample values
                sample = df[df_col].dropna().head(10).tolist()
                print(f"      First 10 values: {sample}")
                found = True
                break
        
        if not found:
            print(f"\n   {col}: NOT FOUND")
    
    # Check if ckd_stage exists
    print(f"\n[INFO] CKD STAGE COLUMN:")
    stage_col = None
    for col in df.columns:
        if 'stage' in col.lower() or 'class' in col.lower():
            stage_col = col
            print(f"   Found: {col}")
            print(f"   Distribution:")
            print(df[col].value_counts())
            break
    
    if not stage_col:
        print("   [INFO] No stage/class column found - will auto-generate")
        
        # Simulate auto-labeling
        print(f"\n[SIMULATE] AUTO-LABELING:")
        print(f"   Using thresholds:")
        print(f"      Stage 1: creatinine < 1.2")
        print(f"      Stage 2: creatinine 1.2-2.0")
        print(f"      Stage 3: creatinine 2.0-3.5")
        print(f"      Stage 4: creatinine 3.5-5.0")
        print(f"      Stage 5: creatinine >= 5.0")
        
        # Find creatinine column
        creat_col = None
        for col in df.columns:
            if 'creatinine' in col.lower():
                creat_col = col
                break
        
        if creat_col:
            def assign_stage(creat):
                if pd.isna(creat): return 'Stage 1'
                creat = float(creat)
                if creat < 1.2: return 'Stage 1'
                elif creat < 2.0: return 'Stage 2'
                elif creat < 3.5: return 'Stage 3'
                elif creat < 5.0: return 'Stage 4'
                else: return 'Stage 5'
            
            df['predicted_stage'] = df[creat_col].apply(assign_stage)
            print(f"\n   Predicted stage distribution:")
            print(df['predicted_stage'].value_counts())
            
            if df['predicted_stage'].value_counts().iloc[0] / len(df) > 0.8:
                print(f"\n   [WARNING] {df['predicted_stage'].value_counts().iloc[0] / len(df) * 100:.1f}% patients in same stage!")
                print(f"   This might be why you're seeing uniform predictions.")
                print(f"\n   [ISSUE IDENTIFIED]:")
                print(f"      Most creatinine values are < 1.2 (normal range)")
                print(f"      This means most patients are healthy (Stage 1)")
                print(f"      This is MEDICALLY ACCURATE, not an error!")
                print(f"\n   [RECOMMENDATION]:")
                print(f"      If you want to test predictions across different stages,")
                print(f"      you need a dataset with more CKD patients (higher creatinine).")
else:
    print(f"[ERROR] File not found!")
    print(f"   Please check the path is correct")

# Check cleaned dataset
print(f"\n\n[CHECK] CLEANED DATASET")
cleaned_path = r"c:\Users\aravi\ckd1\results\cleaned_data.csv"
print(f"Path: {cleaned_path}")

if os.path.exists(cleaned_path):
    df_clean = pd.read_csv(cleaned_path)
    print(f"[OK] Cleaned file found!")
    print(f"   Rows: {len(df_clean)}")
    print(f"   Columns: {len(df_clean.columns)}")
    
    if 'ckd_stage' in df_clean.columns:
        print(f"\n   Stage distribution:")
        print(df_clean['ckd_stage'].value_counts())
else:
    print(f"[ERROR] Cleaned file not found!")
    print(f"   Run the workflow first:")
    print(f"   python run_ckd_workflow.py")

# Check model
print(f"\n\n[CHECK] MODEL FILES")
model_path = r"c:\Users\aravi\ckd1\results\ckd_model.h5"
if os.path.exists(model_path):
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"[OK] Model found! ({size_mb:.2f} MB)")
else:
    print(f"[ERROR] Model not found!")

print("\n" + "="*70)
print("DIAGNOSIS COMPLETE")
print("="*70)

print("\n[INFO] OUTPUT LOCATIONS:")
print(f"   Original Dataset: {dataset_path}")
print(f"   Cleaned Dataset:  c:\\Users\\aravi\\ckd1\\results\\cleaned_data.csv")
print(f"   Trained Model:    c:\\Users\\aravi\\ckd1\\results\\ckd_model.h5")
print(f"   Preprocessor:     c:\\Users\\aravi\\ckd1\\results\\preprocessor.pkl")
print(f"   Reports:          c:\\Users\\aravi\\ckd1\\results\\prediction_report_*.txt")

print("\n[INFO] TO ACCESS YOUR CLEANED DATASET:")
print(f"   1. Open File Explorer")
print(f"   2. Navigate to: C:\\Users\\aravi\\ckd1\\results\\")
print(f"   3. Open: cleaned_data.csv")
print(f"\n   OR use Python:")
print(f"   >>> import pandas as pd")
print(f"   >>> df = pd.read_csv(r'c:\\Users\\aravi\\ckd1\\results\\cleaned_data.csv')")
print(f"   >>> print(df.head())")

print("\n" + "="*70)
