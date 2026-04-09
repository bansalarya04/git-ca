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