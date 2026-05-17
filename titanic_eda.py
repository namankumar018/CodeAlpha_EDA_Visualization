import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Data load
df = sns.load_dataset('titanic')
print(df.shape)
print(df.isnull().sum())

# Data cleaning
df['age'].fillna(df['age'].median(), inplace=True)
df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)
df.drop('deck', axis=1, inplace=True)

# Visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Titanic EDA Dashboard', fontsize=16)

sns.countplot(x='survived', data=df, ax=axes[0,0], palette=['#E24B4A','#1D9E75'])
axes[0,0].set_title('Survival Count')
axes[0,0].set_xticklabels(['Dead', 'Survived'])

sns.barplot(x='sex', y='survived', data=df, ax=axes[0,1], palette='Set2')
axes[0,1].set_title('Survival Rate by Gender')

sns.barplot(x='pclass', y='survived', data=df, ax=axes[0,2], palette='Blues_d')
axes[0,2].set_title('Survival Rate by Class')

df['age'].hist(bins=30, ax=axes[1,0], color='#378ADD', alpha=0.8)
axes[1,0].set_title('Age Distribution')

df.boxplot(column='fare', by='pclass', ax=axes[1,1])
axes[1,1].set_title('Fare by Class')

num_df = df[['survived','pclass','age','sibsp','parch','fare']]
sns.heatmap(num_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1,2])
axes[1,2].set_title('Correlation Heatmap')

plt.tight_layout()
plt.savefig('titanic_eda.png', dpi=150, bbox_inches='tight')
plt.show()
print("Done!")
