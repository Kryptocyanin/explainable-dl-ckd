"""
Automatic Data Cleaning and Preprocessing for CKD Diagnosis
Handles missing values, normalization, encoding automatically
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class AutoDataCleaner:
    """
    Automatically cleans and preprocesses CKD dataset
    - Handles missing values
    - Normalizes numeric features
    - Encodes categorical features
    - Validates data quality
    """
    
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
        
        self.target = 'ckd_stage'
        
        # Expected value ranges for validation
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
        
        self.categorical_mappings = {
            'red_blood_cells': ['normal', 'abnormal'],
            'pus_cell': ['normal', 'abnormal'],
            'pus_cell_clumps': ['present', 'notpresent'],
            'bacteria': ['present', 'notpresent'],
            'hypertension': ['yes', 'no'],
            'diabetes_mellitus': ['yes', 'no'],
            'coronary_artery_disease': ['yes', 'no'],
            'appetite': ['good', 'poor'],
            'pedal_edema': ['yes', 'no'],
            'anemia': ['yes', 'no']
        }
    
    def clean_dataset(self, df, is_training=True):
        """
        Main cleaning function
        
        Args:
            df: Input dataframe
            is_training: If True, expects ckd_stage column or auto-generates it
        
        Returns:
            Cleaned dataframe
        """
        print("=" * 70)
        print("AUTOMATIC DATA CLEANING STARTED")
        print("=" * 70)
        
        original_shape = df.shape
        print(f"\n[DATA] Original Data: {original_shape[0]} rows, {original_shape[1]} columns")
        
        # Step 1: Handle column names
        df = self._standardize_column_names(df)
        
        # Step 2: Handle missing values
        df = self._handle_missing_values(df)
        
        # Step 3: Clean numeric features
        df = self._clean_numeric_features(df)
        
        # Step 4: Clean categorical features
        df = self._clean_categorical_features(df)
        
        # Step 5: Validate data
        df = self._validate_data(df)
        
        # Step 6: Remove duplicates
        df = self._remove_duplicates(df)
        
        # Step 7: Handle target variable if training
        if is_training:
            df = self._handle_target_variable(df)
        
        final_shape = df.shape
        print(f"\n[SUCCESS] Cleaned Data: {final_shape[0]} rows, {final_shape[1]} columns")
        print(f"[INFO] Rows removed: {original_shape[0] - final_shape[0]}")
        print("\n" + "=" * 70)
        print("DATA CLEANING COMPLETED SUCCESSFULLY")
        print("=" * 70 + "\n")
        
        return df
    
    def _standardize_column_names(self, df):
        """Standardize column names to lowercase and remove spaces"""
        print("\n[STEP 1] Standardizing column names...")
        
        # Create mapping of old to new names
        column_mapping = {}
        for col in df.columns:
            # Convert CamelCase to snake_case
            import re
            # Insert underscore before capitals
            new_col = re.sub('([A-Z]+)', r'_\1', col).lower().strip('_')
            # Replace spaces and dashes
            new_col = new_col.replace(' ', '_').replace('-', '_')
            # Remove double underscores
            new_col = re.sub('_+', '_', new_col)
            
            if new_col != col.lower():
                column_mapping[col] = new_col
        
        if column_mapping:
            df = df.rename(columns=column_mapping)
            print(f"   [OK] Renamed {len(column_mapping)} columns")
            print(f"   Examples: SerumCreatinine -> serum_creatinine")
        else:
            df = df.rename(columns=str.lower)
            print(f"   [OK] Column names standardized to lowercase")
        
        return df
    
    def _handle_missing_values(self, df):
        """Handle missing values intelligently"""
        print("\n[STEP 2] Handling missing values...")
        
        total_missing = df.isnull().sum().sum()
        if total_missing == 0:
            print("   [OK] No missing values found")
            return df
        
        print(f"   [WARN] Found {total_missing} missing values")
        
        # Numeric features: fill with median
        for col in self.numeric_features:
            if col in df.columns:
                missing_count = df[col].isnull().sum()
                if missing_count > 0:
                    median_val = df[col].median()
                    df[col].fillna(median_val, inplace=True)
                    print(f"   [OK] {col}: Filled {missing_count} missing with median ({median_val:.2f})")
        
        # Categorical features: fill with mode
        for col in self.categorical_features:
            if col in df.columns:
                missing_count = df[col].isnull().sum()
                if missing_count > 0:
                    mode_val = df[col].mode()[0] if not df[col].mode().empty else 'normal'
                    df[col].fillna(mode_val, inplace=True)
                    print(f"   [OK] {col}: Filled {missing_count} missing with mode ({mode_val})")
        
        return df
    
    def _clean_numeric_features(self, df):
        """Clean and validate numeric features"""
        print("\n[STEP 3] Cleaning numeric features...")
        
        for col in self.numeric_features:
            if col not in df.columns:
                continue
            
            # Convert to numeric, coerce errors
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Fill any new NaN from coercion
            if df[col].isnull().any():
                df[col].fillna(df[col].median(), inplace=True)
            
            # Clip to valid range if specified
            if col in self.valid_ranges:
                min_val, max_val = self.valid_ranges[col]
                before_clip = df[col].copy()
                df[col] = df[col].clip(min_val, max_val)
                clipped_count = (before_clip != df[col]).sum()
                if clipped_count > 0:
                    print(f"   [OK] {col}: Clipped {clipped_count} outliers to range [{min_val}, {max_val}]")
        
        print("   [OK] All numeric features cleaned")
        return df
    
    def _clean_categorical_features(self, df):
        """Clean and standardize categorical features"""
        print("\n[STEP 4] Cleaning categorical features...")
        
        for col in self.categorical_features:
            if col not in df.columns:
                continue
            
            # Convert to string and lowercase
            df[col] = df[col].astype(str).str.lower().str.strip()
            
            # Replace common variations
            replacements = {
                'yes': ['y', 'yes', 'true', '1', 'present'],
                'no': ['n', 'no', 'false', '0', 'absent'],
                'normal': ['normal', 'norm', 'nrml'],
                'abnormal': ['abnormal', 'abnorm', 'abn'],
                'present': ['present', 'pres', 'yes'],
                'notpresent': ['notpresent', 'not present', 'absent', 'no'],
                'good': ['good', 'gd', 'normal'],
                'poor': ['poor', 'pr', 'bad']
            }
            
            for standard_val, variations in replacements.items():
                df[col] = df[col].replace(variations, standard_val)
            
            # Validate against expected values
            if col in self.categorical_mappings:
                valid_values = self.categorical_mappings[col]
                invalid_mask = ~df[col].isin(valid_values)
                invalid_count = invalid_mask.sum()
                
                if invalid_count > 0:
                    # Replace invalid with mode
                    mode_val = df[col].mode()[0] if not df[col].mode().empty else valid_values[0]
                    df.loc[invalid_mask, col] = mode_val
                    print(f"   [OK] {col}: Fixed {invalid_count} invalid values -> {mode_val}")
        
        print("   [OK] All categorical features cleaned")
        return df
    
    def _validate_data(self, df):
        """Final validation checks"""
        print("\n[STEP 5] Validating data quality...")
        
        issues = []
        
        # Check for remaining NaN values
        total_nan = df.isnull().sum().sum()
        if total_nan > 0:
            issues.append(f"Still has {total_nan} NaN values")
        
        # Check for infinite values in numeric columns
        for col in self.numeric_features:
            if col in df.columns:
                inf_count = np.isinf(df[col]).sum()
                if inf_count > 0:
                    df[col] = df[col].replace([np.inf, -np.inf], df[col].median())
                    issues.append(f"{col} had {inf_count} infinite values (fixed)")
        
        if issues:
            for issue in issues:
                print(f"   [WARN] {issue}")
        else:
            print("   [OK] Data quality validated successfully")
        
        return df
    
    def _remove_duplicates(self, df):
        """Remove duplicate rows"""
        print("\n[STEP 6] Removing duplicates...")
        
        before_count = len(df)
        df = df.drop_duplicates()
        after_count = len(df)
        duplicates_removed = before_count - after_count
        
        if duplicates_removed > 0:
            print(f"   [OK] Removed {duplicates_removed} duplicate rows")
        else:
            print("   [OK] No duplicates found")
        
        return df
    
    def _handle_target_variable(self, df):
        """Handle target variable (ckd_stage)"""
        print("\n[STEP 7] Handling target variable...")
        
        # Check for 'diagnosis' column (binary 0/1)
        if 'diagnosis' in df.columns and self.target not in df.columns:
            print(f"   [INFO] Found 'diagnosis' column - this will be used to auto-label CKD stages")
            # Don't convert diagnosis to ckd_stage here - let auto_label_ckd_stage handle it
            # Just keep the diagnosis column for now
            print(f"   [OK] Diagnosis column retained for auto-labeling")
        elif self.target in df.columns:
            # Standardize stage names
            df[self.target] = df[self.target].astype(str).str.strip()
            
            # Map variations to standard format
            stage_mapping = {
                '1': 'Stage 1', 'stage1': 'Stage 1', 'stage 1': 'Stage 1',
                '2': 'Stage 2', 'stage2': 'Stage 2', 'stage 2': 'Stage 2',
                '3': 'Stage 3', 'stage3': 'Stage 3', 'stage 3': 'Stage 3',
                '4': 'Stage 4', 'stage4': 'Stage 4', 'stage 4': 'Stage 4',
                '5': 'Stage 5', 'stage5': 'Stage 5', 'stage 5': 'Stage 5'
            }
            
            df[self.target] = df[self.target].replace(stage_mapping)
            print(f"   [OK] Target variable standardized")
        else:
            print(f"   [WARN] No ckd_stage column - will auto-generate during training")
        
        return df
    
    def get_cleaning_report(self, df_before, df_after):
        """Generate detailed cleaning report"""
        report = {
            'rows_before': len(df_before),
            'rows_after': len(df_after),
            'rows_removed': len(df_before) - len(df_after),
            'columns_before': len(df_before.columns),
            'columns_after': len(df_after.columns),
            'missing_values_before': df_before.isnull().sum().sum(),
            'missing_values_after': df_after.isnull().sum().sum(),
            'duplicates_removed': len(df_before) - len(df_before.drop_duplicates())
        }
        return report


def clean_ckd_data(file_path, output_path=None, is_training=True):
    """
    Convenience function to clean CKD dataset
    
    Args:
        file_path: Path to input CSV file
        output_path: Path to save cleaned CSV (optional)
        is_training: Whether this is training data
    
    Returns:
        Cleaned dataframe
    """
    # Read data
    print(f"\n[FILE] Reading data from: {file_path}")
    df = pd.read_csv(file_path)
    
    # Clean data
    cleaner = AutoDataCleaner()
    df_cleaned = cleaner.clean_dataset(df, is_training=is_training)
    
    # Save if output path provided
    if output_path:
        df_cleaned.to_csv(output_path, index=False)
        print(f"\n[SAVE] Cleaned data saved to: {output_path}")
    
    return df_cleaned


if __name__ == "__main__":
    # Example usage
    print("CKD Data Cleaner - Automatic Data Preprocessing")
    print("=" * 70)
    
    # Example: Clean a dataset
    # df_cleaned = clean_ckd_data('raw_data.csv', 'cleaned_data.csv')
