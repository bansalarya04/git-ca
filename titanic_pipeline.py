import pandas as pd

df = pd.read_csv('train_and_test2.csv')

df = df.drop(columns=[col for col in df.columns if 'zero' in col.lower() or col == 'Passengerid'])

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Fare'] = df['Fare'].fillna(df['Fare'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

df.to_csv('processed.csv', index=False)

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('processed.csv')

sns.countplot(data=df, x='2urvived')
plt.savefig('eda1.png')
plt.close()

sns.histplot(df['Age'], kde=True)
plt.savefig('eda2.png')
plt.close()


import pandas as pd

df = pd.read_csv('processed.csv')

df['FamilySize'] = df['sibsp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

df.to_csv('features.csv', index=False)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv('features.csv')

X = df.drop(columns=['2urvived'])
y = df['2urvived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
model.fit(X_train, y_train)

import joblib
joblib.dump(model, 'model.pkl')


import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
import joblib

df = pd.read_csv('features.csv')

X = df.drop(columns=['2urvived'])
y = df['2urvived']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = joblib.load('model.pkl')

y_pred = model.predict(X_test)

print(accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))