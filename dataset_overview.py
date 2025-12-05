import pandas as pd
import sys

def analyze_dataset(df, dataset_name="Dataset"):
    """Analyze and display dataset information."""
    print(f"\n{'='*80}")
    print(f"{dataset_name} Overview")
    print("="*80)
    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print("\n")

    print("Unique Values per Column")
    print("="*80)

    for column in df.columns:
        unique_values = df[column].unique()
        num_unique = len(unique_values)
        
        print(f"\n{column}:")
        print(f"  Number of unique values: {num_unique}")
        
        if num_unique <= 20:
            print(f"  Values: {sorted(unique_values, key=lambda x: (x is None, x))}")
        else:
            print(f"  Sample values (first 20): {sorted(unique_values, key=lambda x: (x is None, x))[:20]}")
            print(f"  (Showing first 20 of {num_unique} unique values)")
        
        null_count = df[column].isnull().sum()
        if null_count > 0:
            print(f"  Missing values: {null_count} ({null_count/len(df)*100:.2f}%)")

    print("\n" + "="*80)
    print("\nData Types:")
    print(df.dtypes)

    print("\n" + "="*80)
    print("\nMissing Values Summary:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("No missing values")

    if 'Churn' in df.columns:
        print("\n" + "="*80)
        print("\nChurn Distribution:")
        print(df['Churn'].value_counts())
        if df['Churn'].dtype == 'int64':
            churn_rate = df['Churn'].sum() / len(df) * 100
        else:
            churn_rate = (df['Churn'] == 'Yes').sum() / len(df) * 100
        print(f"Churn Rate: {churn_rate:.2f}%")
    
    print("\n")

if __name__ == "__main__":
    # Check if specific file argument provided
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
        df = pd.read_csv(filepath)
        analyze_dataset(df, f"Dataset: {filepath}")
    else:
        # Analyze raw dataset
        print("\n" + "="*80)
        print("ANALYZING RAW DATASET")
        print("="*80)
        df_raw = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
        analyze_dataset(df_raw, "Raw Dataset")
        
        # Check if processed data exists
        try:
            print("\n" + "="*80)
            print("ANALYZING PROCESSED DATASET")
            print("="*80)
            df_processed = pd.read_csv('processed_data.csv')
            analyze_dataset(df_processed, "Processed Dataset")
            
            # Comparison summary
            print("\n" + "="*80)
            print("COMPARISON SUMMARY")
            print("="*80)
            print(f"Raw dataset columns: {len(df_raw.columns)}")
            print(f"Processed dataset columns: {len(df_processed.columns)}")
            print(f"Features added/expanded: {len(df_processed.columns) - len(df_raw.columns)}")
            print(f"Rows (both): {len(df_raw)}")
            
        except FileNotFoundError:
            print("\n" + "="*80)
            print("Note: processed_data.csv not found.")
            print("Run 'python preprocessing.py' first to generate processed data.")
            print("="*80)