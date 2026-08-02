"""
Titanic Survival Prediction
Step 1-3: Data Loading, Exploration & EDA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------
# Step 1: Load Data
# ------------------------------
df = pd.read_csv('data/train.csv')

# ------------------------------
# Step 2: Initial Exploration
# ------------------------------
print("=" * 50)
print("First 5 rows:")
print("=" * 50)
print(df.head())

print("\n" + "=" * 50)
print("Data Info:")
print("=" * 50)
print(df.info())

print("\n" + "=" * 50)
print("Statistical Summary:")
print("=" * 50)
print(df.describe())

print("\n" + "=" * 50)
print("Missing Values per Column:")
print("=" * 50)
print(df.isnull().sum())

# ------------------------------
# Step 3: EDA (Exploratory Data Analysis)
# ------------------------------

# Overall survival count
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df)
plt.title('Overall Survival Count')
plt.xlabel('Survived (0 = No, 1 = Yes)')
plt.savefig('images/overall_survival.png')
plt.show()

# Survival by Gender
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', hue='Sex', data=df)
plt.title('Survival by Gender')
plt.savefig('images/survival_by_gender.png')
plt.show()

# Survival by Passenger Class
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', hue='Pclass', data=df)
plt.title('Survival by Passenger Class')
plt.savefig('images/survival_by_class.png')
plt.show()

# Age Distribution
plt.figure(figsize=(6, 4))
sns.histplot(df['Age'].dropna(), kde=True, bins=30)
plt.title('Age Distribution')
plt.savefig('images/age_distribution.png')
plt.show()

# Correlation Heatmap (numerical columns only)
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('images/correlation_heatmap.png')
plt.show()