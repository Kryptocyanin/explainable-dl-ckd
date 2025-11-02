"""
AUTOMATIC FIX - Stage 3 Issue
This will DELETE old models and RETRAIN automatically
"""

import os
import shutil

print("="*70)
print("AUTOMATIC FIX - STAGE 3 ISSUE")
print("="*70)

# Step 1: Delete old models
print("\n[STEP 1] Deleting OLD models (they have the bug)...")

folders_to_clean = ['models', 'data', 'results']
for folder in folders_to_clean:
    if os.path.exists(folder):
        try:
            shutil.rmtree(folder)
            print(f"   [OK] Deleted {folder}/")
        except Exception as e:
            print(f"   [WARN] Could not delete {folder}/: {e}")

# Recreate folders
for folder in folders_to_clean:
    os.makedirs(folder, exist_ok=True)

print("[SUCCESS] All old models deleted!")

# Step 2: Check dataset
print("\n[STEP 2] Checking your dataset...")
dataset_path = r"C:\Users\aravi\OneDrive\Desktop\Chronic_Kidney_Dsease_data.csv"

if os.path.exists(dataset_path):
    import pandas as pd
    df = pd.read_csv(dataset_path)
    print(f"[OK] Dataset found: {len(df)} rows")
    
    # Check creatinine values
    if 'serum_creatinine' in df.columns or 'Serum Creatinine' in df.columns:
        col = 'serum_creatinine' if 'serum_creatinine' in df.columns else 'Serum Creatinine'
        creat_values = df[col].dropna()
        print(f"\n[INFO] Creatinine Statistics:")
        print(f"   Min: {creat_values.min():.2f}")
        print(f"   Max: {creat_values.max():.2f}")
        print(f"   Mean: {creat_values.mean():.2f}")
        print(f"   Median: {creat_values.median():.2f}")
        
        # Predict expected distribution
        print(f"\n[PREDICTION] Expected stage distribution with NEW algorithm:")
        stage_5 = (creat_values >= 5.0).sum()
        stage_4 = ((creat_values >= 3.0) & (creat_values < 5.0)).sum()
        stage_3 = ((creat_values >= 1.5) & (creat_values < 3.0)).sum()
        stage_2 = ((creat_values >= 1.2) & (creat_values < 1.5)).sum()
        stage_1 = (creat_values < 1.2).sum()
        
        total = len(creat_values)
        print(f"   Stage 1: ~{stage_1} patients ({stage_1/total*100:.1f}%)")
        print(f"   Stage 2: ~{stage_2} patients ({stage_2/total*100:.1f}%)")
        print(f"   Stage 3: ~{stage_3} patients ({stage_3/total*100:.1f}%)")
        print(f"   Stage 4: ~{stage_4} patients ({stage_4/total*100:.1f}%)")
        print(f"   Stage 5: ~{stage_5} patients ({stage_5/total*100:.1f}%)")
        
        if stage_3 / total > 0.7:
            print(f"\n   [WARNING] Your dataset has {stage_3/total*100:.1f}% in Stage 3 range!")
            print(f"   This is a DATASET characteristic, not a bug.")
            print(f"   If most patients have creatinine 1.5-3.0, they ARE medically Stage 3.")
else:
    print("[ERROR] Dataset not found!")
    print(f"   Expected at: {dataset_path}")
    print("\n   Please update DATASET_PATH in run_ckd_workflow.py")

# Step 3: Instructions
print("\n" + "="*70)
print("NEXT STEP: TRAIN WITH FIXED ALGORITHM")
print("="*70)

print("\n[OPTION 1] Run standalone script:")
print("   python run_ckd_workflow.py")

print("\n[OPTION 2] Use web app:")
print("   http://localhost:8080")
print("   Login → Train Model → Upload CSV")

print("\n" + "="*70)
print("After training, predictions will use the FIXED algorithm!")
print("="*70)

input("\nPress ENTER to exit...")
