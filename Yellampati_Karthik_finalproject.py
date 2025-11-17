#!/usr/bin/env python
# coding: utf-8

# In[115]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, brier_score_loss

import torch
import torch.nn as nn
import torch.optim as optim

np.random.seed(42)
torch.manual_seed(42)

print("Libraries imported")


# In[117]:


diabetes_data = pd.read_csv('diabetes_prediction_dataset.csv')

print("Original dataset:")
print(f"Shape: {diabetes_data.shape}")
print(f"Diabetes count: {diabetes_data['diabetes'].value_counts()}")

sample_size = 3000
diabetes_positive = diabetes_data[diabetes_data['diabetes'] == 1]
diabetes_negative = diabetes_data[diabetes_data['diabetes'] == 0]

positive_ratio = len(diabetes_positive) / len(diabetes_data)
n_positive = int(sample_size * positive_ratio)
n_negative = sample_size - n_positive

positive_sample = diabetes_positive.sample(n=n_positive, random_state=42)
negative_sample = diabetes_negative.sample(n=n_negative, random_state=42)

df = pd.concat([positive_sample, negative_sample])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\nSampled dataset:")
print(f"Shape: {df.shape}")
print(f"Diabetes count: {df['diabetes'].value_counts()}")
print(df.head())


# In[121]:


# Data Preprocessing
print("Dataset Info:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())

# Convert categorical variables to numerical
df['gender'] = df['gender'].map({'Female': 0, 'Male': 1, 'Other': 2})
smoking_mapping = {'never': 0, 'No Info': 1, 'former': 2, 'current': 3, 'ever': 4, 'not current': 5}
df['smoking_history'] = df['smoking_history'].map(smoking_mapping)

print("\nPreprocessed Data Types:")
print(df.dtypes)
print(f"\nFinal Dataset Shape: {df.shape}")


# In[123]:


# Prepare features and target
X = df.drop('diabetes', axis=1)
y = df['diabetes']

print(f"Features: {X.shape}, Target: {y.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# Scale features for models that require it
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Data prepared")


# In[13]:


# Cell 5: Check Data Imbalance
print("Checking Data Imbalance")

class_counts = df['diabetes'].value_counts()
print("Class distribution:")
print(class_counts)

imbalance_ratio = class_counts[0] / class_counts[1]
print(f"Imbalance ratio (negative/positive): {imbalance_ratio:.2f}")

plt.figure(figsize=(8, 5))
class_counts.plot(kind='bar')
plt.title('Class Distribution - Diabetes')
plt.xlabel('Diabetes (0=No, 1=Yes)')
plt.ylabel('Count')
plt.show()


# In[125]:


# Create copy for preprocessing
df_processed = df.copy()

print(f"Original data: {df.shape}")
print(f"Processed data: {df_processed.shape}")
print("Data copy created")


# In[127]:


# Feature distributions by diabetes status
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

features = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
titles = ['Age Distribution', 'BMI Distribution', 'HbA1c Level Distribution', 'Blood Glucose Distribution']

for i, (feature, title) in enumerate(zip(features, titles)):
    row, col = i // 3, i % 3
    sns.histplot(data=df, x=feature, hue='diabetes', ax=axes[row, col])
    axes[row, col].set_title(title)

# Categorical features
pd.crosstab(df['hypertension'], df['diabetes']).plot(kind='bar', ax=axes[1, 1])
axes[1, 1].set_title('Hypertension vs Diabetes')

pd.crosstab(df['heart_disease'], df['diabetes']).plot(kind='bar', ax=axes[1, 2])
axes[1, 2].set_title('Heart Disease vs Diabetes')

plt.tight_layout()
plt.show()


# In[29]:


# 3. Distribution of key features by diabetes status
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# HbA1c vs Blood Glucose colored by diabetes
scatter = axes[0,0].scatter(df['HbA1c_level'], df['blood_glucose_level'], 
                           c=df['diabetes'], cmap='coolwarm', alpha=0.6)
axes[0,0].set_xlabel('HbA1c Level')
axes[0,0].set_ylabel('Blood Glucose Level')
axes[0,0].set_title('HbA1c vs Blood Glucose')
plt.colorbar(scatter, ax=axes[0,0])

# Age distribution by diabetes
sns.histplot(data=df, x='age', hue='diabetes', ax=axes[0,1], kde=True)
axes[0,1].set_title('Age Distribution by Diabetes')

# BMI distribution by diabetes
sns.boxplot(data=df, x='diabetes', y='bmi', ax=axes[1,0])
axes[1,0].set_title('BMI by Diabetes Status')

# Hypertension and heart disease combination
ct = pd.crosstab([df['hypertension'], df['heart_disease']], df['diabetes'])
ct.plot(kind='bar', ax=axes[1,1])
axes[1,1].set_title('Hypertension & Heart Disease vs Diabetes')
axes[1,1].legend(['No Diabetes', 'Diabetes'])

plt.tight_layout()
plt.show()


# In[31]:


# 4. Feature importance preview (correlation with target)
target_corr = df.corr()['diabetes'].drop('diabetes').sort_values(ascending=False)
plt.figure(figsize=(10, 6))
target_corr.plot(kind='barh', color='skyblue')
plt.title('Feature Correlation with Diabetes')
plt.xlabel('Correlation Coefficient')
plt.tight_layout()
plt.show()


# In[145]:


# Setup 10-fold cross validation
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

X = df_processed.drop('diabetes', axis=1)
y = df_processed['diabetes']

kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

print("10-fold CV setup complete")
print(f"Data: {X.shape}")


# In[147]:


# Feature Preparation and Scaling
print("Feature Preparation and Scaling")
X = df_processed.drop('diabetes', axis=1)
y = df_processed['diabetes']
print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print("Features scaled successfully")


# In[149]:


# Define LSTM Model Architecture
class DiabetesLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(DiabetesLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return self.sigmoid(out)

print("LSTM model architecture defined")


# In[39]:


# Define Metrics Calculation Function
def calculate_metrics(y_true, y_pred, y_pred_proba=None):
    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()
    
    P = TP + FN
    N = TN + FP
    total = TP + TN + FP + FN
    
    TPR = TP / P if P > 0 else 0
    TNR = TN / N if N > 0 else 0
    FPR = FP / N if N > 0 else 0
    FNR = FN / P if P > 0 else 0
    
    Accuracy = (TP + TN) / total
    Balanced_Accuracy = (TPR + TNR) / 2
    Precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    Recall = TPR
    F1 = 2 * (Precision * Recall) / (Precision + Recall) if (Precision + Recall) > 0 else 0
    Error_Rate = (FP + FN) / total
    
    TSS = TPR - FPR
    expected_correct_random = ((TP + FN) * (TP + FP) + (TN + FP) * (TN + FN)) / total
    HSS = (TP + TN - expected_correct_random) / (total - expected_correct_random) if (total - expected_correct_random) > 0 else 0
    
    Brier_Score = brier_score_loss(y_true, y_pred_proba) if y_pred_proba is not None else 0
    AUC = roc_auc_score(y_true, y_pred_proba) if y_pred_proba is not None else 0
    
    majority_class_prob = y_true.mean()
    BS_climatology = brier_score_loss(y_true, [majority_class_prob] * len(y_true))
    BSS = 1 - (Brier_Score / BS_climatology) if BS_climatology > 0 else 0
    
    metrics = {
        'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN, 'P': P, 'N': N,
        'TPR': TPR, 'TNR': TNR, 'FPR': FPR, 'FNR': FNR,
        'Accuracy': Accuracy, 'Balanced_Accuracy': Balanced_Accuracy,
        'Precision': Precision, 'Recall': Recall, 'F1': F1, 'Error_Rate': Error_Rate,
        'TSS': TSS, 'HSS': HSS, 'Brier_Score': Brier_Score, 'AUC': AUC, 'BSS': BSS
    }
    
    return metrics

print("Metrics calculation function defined")


# In[171]:


# Hyperparameter tuning Random Forest and SVM
rf_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10]
}

svm_params = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf']
}
X_clean = X.drop(['gender', 'smoking_history'], axis=1)
scaler = StandardScaler()
X_scaled_clean = scaler.fit_transform(X_clean)
X_scaled_clean = pd.DataFrame(X_scaled_clean, columns=X_clean.columns)
rf_model = RandomForestClassifier(random_state=42)
svm_model = SVC(probability=True, random_state=42)
rf_grid = GridSearchCV(rf_model, rf_params, cv=5, scoring='accuracy', n_jobs=-1)
svm_grid = GridSearchCV(svm_model, svm_params, cv=5, scoring='accuracy', n_jobs=-1)
rf_grid.fit(X_scaled_clean, y)
svm_grid.fit(X_scaled_clean, y)
best_rf = rf_grid.best_estimator_
best_svm = svm_grid.best_estimator_
print(f"RF best: {rf_grid.best_params_}")
print(f"SVM best: {svm_grid.best_params_}")


# In[43]:


# Setup 10-Fold Cross-Validation Framework
print("Setting up 10-Fold Cross-Validation Framework")
# Initialize 10-fold stratified cross-validation
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
# Create dictionaries to store results for all models
rf_results = []
svm_results = []
lstm_results = []
print("10-fold cross-validation framework ready")
print(f"Total samples: {len(X_scaled)}")
print(f"Number of folds: 10")
print("Results storage initialized for all three models")


# In[49]:


# 10-Fold Cross Validation for All Models
rf_model = RandomForestClassifier(**rf_grid.best_params_, random_state=42)
svm_model = SVC(**svm_grid.best_params_, probability=True, random_state=42)
input_size = X_scaled.shape[1]
all_results = []
fold_num = 1
for train_idx, test_idx in kf.split(X_scaled, y):
    print(f"\n----- Iteration {fold_num} -----")
    X_train, X_test = X_scaled.iloc[train_idx], X_scaled.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    X_train_np = X_train.values
    X_test_np = X_test.values
    y_train_np = y_train.values
    y_test_np = y_test.values
    
    # Train RF and SVM
    rf_model.fit(X_train_np, y_train_np)
    svm_model.fit(X_train_np, y_train_np)
    rf_pred = rf_model.predict(X_test_np)
    rf_proba = rf_model.predict_proba(X_test_np)[:, 1]
    svm_pred = svm_model.predict(X_test_np)
    svm_proba = svm_model.predict_proba(X_test_np)[:, 1]
    # Train LSTM
    lstm_model = DiabetesLSTM(input_size, 64, 2, 1)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(lstm_model.parameters(), lr=0.001)
    X_train_tensor = torch.FloatTensor(X_train_np).unsqueeze(1)
    y_train_tensor = torch.FloatTensor(y_train_np).unsqueeze(1)
    X_test_tensor = torch.FloatTensor(X_test_np).unsqueeze(1)
    for epoch in range(100):
        lstm_model.train()
        optimizer.zero_grad()
        outputs = lstm_model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()
    lstm_model.eval()
    with torch.no_grad():
        lstm_proba = lstm_model(X_test_tensor).numpy().flatten()
        lstm_pred = (lstm_proba > 0.5).astype(int)
    # Calculate and display metrics
    rf_metrics = calculate_metrics(y_test_np, rf_pred, rf_proba)
    svm_metrics = calculate_metrics(y_test_np, svm_pred, svm_proba)
    lstm_metrics = calculate_metrics(y_test_np, lstm_pred, lstm_proba)
    all_results.append({
        'Fold': fold_num,
        'RF': rf_metrics,
        'SVM': svm_metrics,
        'LSTM': lstm_metrics
    })
    metrics_display = ['TP', 'TN', 'FP', 'FN', 'TPR', 'TNR', 'FPR', 'FNR', 
                      'Precision', 'F1', 'Accuracy', 'Error_Rate', 'Balanced_Accuracy', 
                      'TSS', 'HSS', 'Brier_Score', 'AUC']
    print(f"{'Metric':<15} {'RF':<6} {'SVM':<6} {'LSTM':<6}")
    for metric in metrics_display:
        rf_val = rf_metrics[metric]
        svm_val = svm_metrics[metric]
        lstm_val = lstm_metrics[metric]
        if metric in ['TP', 'TN', 'FP', 'FN']:
            print(f"{metric:<15} {rf_val:<6.0f} {svm_val:<6.0f} {lstm_val:<6.0f}")
        else:
            print(f"{metric:<15} {rf_val:<6.2f} {svm_val:<6.2f} {lstm_val:<6.2f}")
    fold_num += 1


# In[69]:


# Results of Random Forest through 10 folds
print("Random Forest All Folds Results")
metrics_display = ['TP', 'TN', 'FP', 'FN', 'TPR', 'TNR', 'FPR', 'FNR', 
                  'Precision', 'F1', 'Accuracy', 'Error_Rate', 'Balanced_Accuracy', 
                  'TSS', 'HSS', 'Brier_Score', 'AUC']
header = f"{'Metric':<12}" + "".join([f"{i:<7}" for i in range(1, 11)]) + f"{'Avg':<7}"
print(header)
for metric in metrics_display:
    row = f"{metric:<12}"
    for fold in all_results:
        value = fold['RF'][metric]
        if metric in ['TP', 'TN', 'FP', 'FN']:
            row += f"{value:<7.0f}"
        else:
            row += f"{value:<7.3f}"
    avg_val = avg_rf[metric]
    if metric in ['TP', 'TN', 'FP', 'FN']:
        row += f"{avg_val:<7.1f}"
    else:
        row += f"{avg_val:<7.3f}"
    print(row)


# In[71]:


# Results of SVM through 10 folds
print("SVM All Folds Results")
metrics_display = ['TP', 'TN', 'FP', 'FN', 'TPR', 'TNR', 'FPR', 'FNR', 
                  'Precision', 'F1', 'Accuracy', 'Error_Rate', 'Balanced_Accuracy', 
                  'TSS', 'HSS', 'Brier_Score', 'AUC']
header = f"{'Metric':<12}" + "".join([f"{i:<7}" for i in range(1, 11)]) + f"{'Avg':<7}"
print(header)
for metric in metrics_display:
    row = f"{metric:<12}"
    for fold in all_results:
        value = fold['SVM'][metric]
        if metric in ['TP', 'TN', 'FP', 'FN']:
            row += f"{value:<7.0f}"
        else:
            row += f"{value:<7.3f}"
    avg_val = avg_svm[metric]
    if metric in ['TP', 'TN', 'FP', 'FN']:
        row += f"{avg_val:<7.1f}"
    else:
        row += f"{avg_val:<7.3f}"
    print(row)


# In[73]:


# Results of LSTM through 10 folds
print("LSTM All Folds Results")
metrics_display = ['TP', 'TN', 'FP', 'FN', 'TPR', 'TNR', 'FPR', 'FNR', 
                  'Precision', 'F1', 'Accuracy', 'Error_Rate', 'Balanced_Accuracy', 
                  'TSS', 'HSS', 'Brier_Score', 'AUC']
header = f"{'Metric':<12}" + "".join([f"{i:<7}" for i in range(1, 11)]) + f"{'Avg':<7}"
print(header)
for metric in metrics_display:
    row = f"{metric:<12}"
    for fold in all_results:
        value = fold['LSTM'][metric]
        if metric in ['TP', 'TN', 'FP', 'FN']:
            row += f"{value:<7.0f}"
        else:
            row += f"{value:<7.3f}"
    avg_val = avg_lstm[metric]
    if metric in ['TP', 'TN', 'FP', 'FN']:
        row += f"{avg_val:<7.1f}"
    else:
        row += f"{avg_val:<7.3f}"
    print(row)


# In[83]:


# ROC Curve for Random Forest
print("Random Forest ROC Curve")
fpr_rf, tpr_rf, _ = roc_curve(y_test_full, rf_proba)
auc_rf = roc_auc_score(y_test_full, rf_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr_rf, tpr_rf, linewidth=2.5, color='blue')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.7)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'Random Forest ROC Curve (AUC = {auc_rf:.3f})')
plt.show()
print(f"Random Forest AUC: {auc_rf:.3f}")


# In[85]:


# ROC Curve for SVM
print("SVM ROC Curve")
fpr_svm, tpr_svm, _ = roc_curve(y_test_full, svm_proba)
auc_svm = roc_auc_score(y_test_full, svm_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr_svm, tpr_svm, linewidth=2.5, color='red')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.7)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'SVM ROC Curve (AUC = {auc_svm:.3f})')
plt.show()
print(f"SVM AUC: {auc_svm:.3f}")


# In[87]:


# ROC Curve for LSTM
print("LSTM ROC Curve")
fpr_lstm, tpr_lstm, _ = roc_curve(y_test_full, lstm_proba)
auc_lstm = roc_auc_score(y_test_full, lstm_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr_lstm, tpr_lstm, linewidth=2.5, color='green')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.7)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'LSTM ROC Curve (AUC = {auc_lstm:.3f})')
plt.show()
print(f"LSTM AUC: {auc_lstm:.3f}")


# In[113]:


# Model Comparison
print("Model Comparison of Average Performance Across All 10 Folds")
# Creating comparison table
metrics_display = ['TP', 'TN', 'FP', 'FN', 'TPR', 'TNR', 'FPR', 'FNR', 
                  'Precision', 'F1', 'Accuracy', 'Error_Rate', 'Balanced_Accuracy', 
                  'TSS', 'HSS', 'Brier_Score', 'AUC']
print(f"{'Metric':<15} {'RF':<8} {'SVM':<8} {'LSTM':<8}")
for metric in metrics_display:
    rf_val = avg_rf[metric]
    svm_val = avg_svm[metric]
    lstm_val = avg_lstm[metric]
    if metric in ['TP', 'TN', 'FP', 'FN']:
        print(f"{metric:<15} {rf_val:<8.1f} {svm_val:<8.1f} {lstm_val:<8.1f}")
    else:
        print(f"{metric:<15} {rf_val:<8.2f} {svm_val:<8.2f} {lstm_val:<8.2f}")


# In[179]:


# Best Model
accuracy = {'RF': avg_rf['Accuracy'], 'SVM': avg_svm['Accuracy'], 'LSTM': avg_lstm['Accuracy']}
f1 = {'RF': avg_rf['F1'], 'SVM': avg_svm['F1'], 'LSTM': avg_lstm['F1']}
auc = {'RF': avg_rf['AUC'], 'SVM': avg_svm['AUC'], 'LSTM': avg_lstm['AUC']}
best_acc = max(accuracy, key=accuracy.get)
best_f1 = max(f1, key=f1.get)
best_auc = max(auc, key=auc.get)
print(f"Best Accuracy: {best_acc} ({accuracy[best_acc]:.3f})")
print(f"Best F1: {best_f1} ({f1[best_f1]:.3f})")
print(f"Best AUC: {best_auc} ({auc[best_auc]:.3f})")
wins = {'RF': 0, 'SVM': 0, 'LSTM': 0}
wins[best_acc] += 1
wins[best_f1] += 1
wins[best_auc] += 1
best_model = max(wins, key=wins.get)
print(f"Best Model: {best_model}")


# In[198]:


jupyter nbconvert your_notebook_name.ipynb --to python

