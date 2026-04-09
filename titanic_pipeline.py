import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("--- Data Gathering ---")
df = pd.read_csv('train_and_test2.csv')
print(df.head())
print(df.info())


print("--- Data Preprocessing ---")
cols_to_drop = [col for col in df.columns if 'zero' in col.lower() or col == 'Passengerid']
df = df.drop(columns=cols_to_drop)

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Fare'] = df['Fare'].fillna(df['Fare'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])


print("--- Exploratory Data Analysis ---")
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='2urvived', hue='Sex')
plt.title('Survival Count by Sex')
plt.savefig('eda_survival_sex.png')
plt.close()

print("--- Feature Engineering ---")
df['FamilySize'] = df['sibsp'] + df['Parch'] + 1


print("--- Model Training ---")
X = df.drop(columns=['2urvived'])
y = df['2urvived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

print("--- Model Evaluation ---")
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))