import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from preprocessing import load_and_clean_data, create_features, encode_features

def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Train and evaluate models."""
    results = {}
    models = {}
    
    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    lr.fit(X_train, y_train)
    y_proba = lr.predict_proba(X_test)[:, 1]
    y_pred = lr.predict(X_test)
    
    models['Logistic Regression'] = lr
    results['Logistic Regression'] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_proba),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred)
    }
    
    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, 
                                 class_weight='balanced', max_depth=10)
    rf.fit(X_train, y_train)
    y_proba = rf.predict_proba(X_test)[:, 1]
    y_pred = rf.predict(X_test)
    
    models['Random Forest'] = rf
    results['Random Forest'] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_proba),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred)
    }
    
    # XGBoost
    scale = len(y_train[y_train==0]) / len(y_train[y_train==1])
    xgb = XGBClassifier(n_estimators=100, random_state=42, learning_rate=0.1, 
                        max_depth=5, scale_pos_weight=scale)
    xgb.fit(X_train, y_train)
    y_proba = xgb.predict_proba(X_test)[:, 1]
    y_pred = xgb.predict(X_test)
    
    models['XGBoost'] = xgb
    results['XGBoost'] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_proba),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred)
    }
    
    return models, results

if __name__ == "__main__":
    df = load_and_clean_data('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df = create_features(df)
    df = encode_features(df)
    
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    models, results = train_and_evaluate(X_train, X_test, y_train, y_test)
    
    print("\nModel Performance:")
    print("-" * 70)
    for name, metrics in results.items():
        print(f"\n{name}:")
        for metric, value in metrics.items():
            print(f"  {metric:10s}: {value:.4f}")
    
    best_model_name = max(results, key=lambda x: results[x]['auc'])
    best_model = models[best_model_name]
    
    print(f"\n{'='*70}")
    print(f"Best Model: {best_model_name} (AUC: {results[best_model_name]['auc']:.4f})")
    print(f"{'='*70}\n")
    
    with open('best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    
    with open('feature_names.pkl', 'wb') as f:
        pickle.dump(X.columns.tolist(), f)
    
    print("Model saved successfully.")
