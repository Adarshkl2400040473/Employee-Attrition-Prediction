import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve)

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

df = pd.read_csv('data/HR_comma_sep.csv')
print("Shape:", df.shape)
print("\nDtypes:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# Drop duplicates (keep first) - common, defensible data-cleaning step
df = df.drop_duplicates()
print("\nShape after dropping duplicates:", df.shape)

df = df.rename(columns={'average_montly_hours': 'average_monthly_hours', 'Department': 'department'})

print("\nAttrition rate:\n", df['left'].value_counts(normalize=True))

# ---------- EDA ----------

# 1. Target distribution
plt.figure(figsize=(5,4))
ax = sns.countplot(x='left', data=df, palette=['#4C72B0','#C44E52'])
ax.set_xticklabels(['Stayed (0)', 'Left (1)'])
plt.title('Employee Attrition Distribution')
plt.ylabel('Number of Employees')
plt.xlabel('')
plt.tight_layout()
plt.savefig('images/01_target_distribution.png')
plt.close()

# 2. Satisfaction vs working hours for employees who left (scatter)
left_df = df[df['left'] == 1]
plt.figure(figsize=(6,5))
plt.scatter(left_df['satisfaction_level'], left_df['average_monthly_hours'],
            alpha=0.3, s=15, c='#C44E52')
plt.xlabel('Satisfaction Level')
plt.ylabel('Average Monthly Hours')
plt.title('Satisfaction vs Working Hours (Employees Who Left)')
plt.tight_layout()
plt.savefig('images/02_satisfaction_vs_hours_left.png')
plt.close()

# 3. Satisfaction level distribution by left
plt.figure(figsize=(6,4))
sns.kdeplot(data=df, x='satisfaction_level', hue='left', fill=True, common_norm=False, alpha=0.4)
plt.title('Satisfaction Level Distribution: Stayed vs Left')
plt.tight_layout()
plt.savefig('images/03_satisfaction_distribution.png')
plt.close()

# 4. Attrition by department
plt.figure(figsize=(9,5))
dept_attr = df.groupby('department')['left'].mean().sort_values(ascending=False)
sns.barplot(x=dept_attr.values, y=dept_attr.index, palette='Reds_r')
plt.xlabel('Attrition Rate')
plt.title('Attrition Rate by Department')
plt.tight_layout()
plt.savefig('images/04_attrition_by_department.png')
plt.close()

# 5. Attrition by salary level
plt.figure(figsize=(5,4))
salary_order = ['low','medium','high']
sal_attr = df.groupby('salary')['left'].mean().reindex(salary_order)
sns.barplot(x=sal_attr.index, y=sal_attr.values, order=salary_order, palette='Blues_r')
plt.ylabel('Attrition Rate')
plt.title('Attrition Rate by Salary Level')
plt.tight_layout()
plt.savefig('images/05_attrition_by_salary.png')
plt.close()

# 6. Attrition by promotion in last 5 years
plt.figure(figsize=(5,4))
promo_attr = df.groupby('promotion_last_5years')['left'].mean()
sns.barplot(x=['Not Promoted','Promoted'], y=promo_attr.values, palette='Greens_r')
plt.ylabel('Attrition Rate')
plt.title('Attrition Rate by Promotion (Last 5 Years)')
plt.tight_layout()
plt.savefig('images/06_attrition_by_promotion.png')
plt.close()

# 7. Correlation heatmap
plt.figure(figsize=(8,6))
num_cols = ['satisfaction_level','last_evaluation','number_project','average_monthly_hours',
            'time_spend_company','Work_accident','left','promotion_last_5years']
sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('images/07_correlation_heatmap.png')
plt.close()

# 8. Number of projects vs attrition
plt.figure(figsize=(6,4))
proj_attr = df.groupby('number_project')['left'].mean()
sns.barplot(x=proj_attr.index, y=proj_attr.values, palette='Oranges_r')
plt.xlabel('Number of Projects')
plt.ylabel('Attrition Rate')
plt.title('Attrition Rate by Number of Projects')
plt.tight_layout()
plt.savefig('images/08_attrition_by_projects.png')
plt.close()

print("\nEDA charts saved.")

# ---------- Feature engineering ----------
data = df.copy()
le_salary = LabelEncoder()
data['salary_encoded'] = le_salary.fit_transform(data['salary'])  # ordinal-ish but fine for tree models
salary_map = {'low':0,'medium':1,'high':2}
data['salary_encoded'] = data['salary'].map(salary_map)

dept_dummies = pd.get_dummies(data['department'], prefix='dept', drop_first=True)
data = pd.concat([data, dept_dummies], axis=1)
data = data.drop(columns=['department','salary'])

X = data.drop(columns=['left'])
y = data['left']

print("\nFeature columns:", list(X.columns))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------- Models ----------
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
}

results = []
roc_data = {}

for name, model in models.items():
    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:,1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:,1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results.append({'Model': name, 'Accuracy': acc, 'Precision': prec,
                     'Recall': rec, 'F1-Score': f1, 'ROC-AUC': auc})

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[name] = (fpr, tpr, auc)

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4.5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Stayed','Left'], yticklabels=['Stayed','Left'])
    plt.title(f'Confusion Matrix - {name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    fname = name.lower().replace(' ', '_')
    plt.savefig(f'images/cm_{fname}.png')
    plt.close()

results_df = pd.DataFrame(results).sort_values('ROC-AUC', ascending=False)
print("\nModel comparison:\n", results_df)
results_df.to_csv('model_results.csv', index=False)

# ROC curve comparison
plt.figure(figsize=(6,5))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
plt.plot([0,1],[0,1],'k--', alpha=0.4)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.tight_layout()
plt.savefig('images/09_roc_comparison.png')
plt.close()

# Feature importance (Random Forest)
rf = models['Random Forest']
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(7,6))
sns.barplot(x=importances.values, y=importances.index, palette='viridis')
plt.title('Feature Importance (Random Forest)')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('images/10_feature_importance.png')
plt.close()

print("\nTop features:\n", importances.head(8))
print("\nAll done.")
