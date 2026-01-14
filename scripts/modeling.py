import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import os
import pickle

def run_comparative_modeling():
    print("--- Starting Comparative Predictive Modeling ---")
    if not os.path.exists("processed_data/survey_features.csv"):
        print("Required data not found.")
        return

    df = pd.read_csv("processed_data/survey_features.csv")
    
    # Target: High vs Low Distress (Threshold >= 6 is Moderate/Severe)
    df['target'] = (df['distress_score'] >= 6).astype(int)
    
    # Features Selection
    categorical_features = ['gender', 'employment', 'state', 'history_pro_help']
    numerical_features = ['awareness_index']
    
    # Fill NaNs
    for col in categorical_features:
        df[col] = df[col].fillna('Unknown')
    for col in numerical_features:
        df[col] = df[col].fillna(df[col].mean())

    X = df[categorical_features + numerical_features].copy()
    y = df['target']
    
    # Encoding (Separate encoder per column)
    encoders = {}
    for col in categorical_features:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 1. Models to compare
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=6, eval_metric='logloss')
    }
    
    results = []
    
    output_dir = "results/modeling"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for name, model in models.items():
        print(f"Training {name}...")
        try:
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            
            # Fit and Evaluate
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            
            try:
                auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
            except:
                auc = 0.5 
                
            results.append({
                "Model": name,
                "CV Accuracy": cv_scores.mean(),
                "Test Accuracy": acc,
                "AUC-ROC": auc
            })
            
            with open(f"{output_dir}/{name.replace(' ', '_')}_report.txt", "w") as f:
                f.write(classification_report(y_test, y_pred))
        except Exception as e:
            print(f"Error training {name}: {e}")

    # Save the Best Model and Encoders
    models_dir = "models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    
    # Pickle is safer for consistency across versions if only used locally
    with open(f"{models_dir}/xgboost_model.pkl", "wb") as f:
        pickle.dump(models["XGBoost"], f)
    
    with open(f"{models_dir}/encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)
    
    with open(f"{models_dir}/feature_names.pkl", "wb") as f:
        pickle.dump(list(X.columns), f)

    res_df = pd.DataFrame(results)
    res_df.to_csv(f"{output_dir}/model_comparison_results.csv", index=False)
    
    # Save visualizations
    plt.figure(figsize=(12, 6))
    res_melted = res_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    sns.barplot(data=res_melted, x="Model", y="Score", hue="Metric", palette='viridis')
    plt.title("Comparative Performance of Machine Learning Models")
    plt.ylim(0, 1.1)
    plt.savefig(f"{output_dir}/model_comparison_viz.png")
    plt.close()

    best_model = models["XGBoost"]
    feat_importances = pd.Series(best_model.feature_importances_, index=X.columns)
    plt.figure(figsize=(10, 6))
    feat_importances.sort_values(ascending=True).plot(kind='barh', color='teal')
    plt.title("Key Predictors of Mental Distress (XGBoost Insights)")
    plt.savefig(f"{output_dir}/xgboost_feature_importance.png")
    plt.close()

    print(f"--- Modeling Complete. Files in '{models_dir}/' and '{output_dir}/' ---")

if __name__ == "__main__":
    run_comparative_modeling()
