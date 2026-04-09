import pandas as pd

df = pd.read_csv('train_and_test2.csv')

df = df.drop(columns=[col for col in df.columns if 'zero' in col.lower() or col == 'Passengerid'])

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Fare'] = df['Fare'].fillna(df['Fare'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

df.to_csv('processed.csv', index=False)

