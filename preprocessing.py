import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_clean_data(filepath):
    """Load and clean the dataset."""
    df = pd.read_csv(filepath)
    
    # Convert TotalCharges to numeric (has spaces for missing values)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    
    # Handle missing values for all columns
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype == 'object':
                # Fill categorical with mode
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                # Fill numeric with median
                df[col] = df[col].fillna(df[col].median())
    
    return df

def create_features(df):
    """Create 5 engineered features."""
    df_new = df.copy()
    
    # Tenure groups
    df_new['tenure_group'] = pd.cut(df_new['tenure'], 
                                     bins=[0, 12, 24, 48, 72],
                                     labels=['0-1yr', '1-2yr', '2-4yr', '4-6yr'])
    
    # Charge ratio
    df_new['charge_ratio'] = df_new['MonthlyCharges'] / (df_new['TotalCharges'] + 1)
    
    # Average charges
    df_new['avg_charges'] = df_new['TotalCharges'] / (df_new['tenure'] + 1)
    
    # Service count
    service_cols = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 
                    'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                    'StreamingTV', 'StreamingMovies']
    df_new['service_count'] = sum((df_new[col] == 'Yes').astype(int) for col in service_cols)
    
    # Premium service indicator
    has_fiber = (df_new['InternetService'] == 'Fiber optic').astype(int)
    has_streaming = ((df_new['StreamingTV'] == 'Yes') | 
                     (df_new['StreamingMovies'] == 'Yes')).astype(int)
    df_new['premium_service'] = has_fiber * has_streaming
    
    return df_new

def encode_features(df):
    """Encode categorical variables."""
    df_encoded = df.copy()
    
    df_encoded['Churn'] = (df_encoded['Churn'] == 'Yes').astype(int)
    
    if 'customerID' in df_encoded.columns:
        df_encoded = df_encoded.drop('customerID', axis=1)
    
    if 'tenure_group' in df_encoded.columns:
        df_encoded['tenure_group'] = df_encoded['tenure_group'].astype(str)
    
    categorical_cols = df_encoded.select_dtypes(include=['object', 'category']).columns.tolist()
    if 'Churn' in categorical_cols:
        categorical_cols.remove('Churn')
    
    df_encoded = pd.get_dummies(df_encoded, columns=categorical_cols, drop_first=True)
    
    return df_encoded

def visualize_comparison(df_original, df_featured, save_path='data_comparison.png'):
    """Create simple comparison charts between original and featured data."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Data Comparison: Original vs Engineered Features', fontsize=14, fontweight='bold')
    
    # 1. Churn by Tenure (original)
    churn_by_tenure = df_original.groupby('tenure')['Churn'].apply(lambda x: (x == 'Yes').mean())
    axes[0, 0].plot(churn_by_tenure.index, churn_by_tenure.values)
    axes[0, 0].set_title('Churn Rate by Tenure (Original)')
    axes[0, 0].set_xlabel('Tenure (months)')
    axes[0, 0].set_ylabel('Churn Rate')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Churn by Tenure Group (featured)
    churn_by_group = df_featured.groupby('tenure_group', observed=True)['Churn'].apply(lambda x: (x == 'Yes').mean())
    axes[0, 1].bar(range(len(churn_by_group)), churn_by_group.values)
    axes[0, 1].set_title('Churn Rate by Tenure Group (Engineered)')
    axes[0, 1].set_xlabel('Tenure Group')
    axes[0, 1].set_ylabel('Churn Rate')
    axes[0, 1].set_xticks(range(len(churn_by_group)))
    axes[0, 1].set_xticklabels(churn_by_group.index, rotation=45)
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # 3. Service Count Distribution
    service_counts = df_featured['service_count'].value_counts().sort_index()
    axes[1, 0].bar(service_counts.index, service_counts.values)
    axes[1, 0].set_title('Service Count Distribution (Engineered)')
    axes[1, 0].set_xlabel('Number of Services')
    axes[1, 0].set_ylabel('Customer Count')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # 4. Churn by Service Count
    churn_by_services = df_featured.groupby('service_count')['Churn'].apply(lambda x: (x == 'Yes').mean())
    axes[1, 1].plot(churn_by_services.index, churn_by_services.values, marker='o')
    axes[1, 1].set_title('Churn Rate by Service Count')
    axes[1, 1].set_xlabel('Number of Services')
    axes[1, 1].set_ylabel('Churn Rate')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved to {save_path}")
    plt.close()

if __name__ == "__main__":
    df_original = load_and_clean_data('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df_featured = create_features(df_original)
    
    visualize_comparison(df_original, df_featured)
    
    df_encoded = encode_features(df_featured)
    print(f"\nOriginal features: {len(df_original.columns)}")
    print(f"After feature engineering: {len(df_featured.columns)}")
    print(f"After encoding: {len(df_encoded.columns)}")
    
    # Test the preprocessing pipeline
    df = load_and_clean_data('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df_featured = create_features(df)
    df_final = encode_features(df_featured)
    
    print(f"\nFinal dataset shape: {df_final.shape}")
    print(f"Churn distribution:\n{df_final['Churn'].value_counts()}")
    
    # Save processed data
    df_final.to_csv('processed_data.csv', index=False)
    print("\nProcessed data saved to 'processed_data.csv'")