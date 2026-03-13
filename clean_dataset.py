import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load raw dataset
df = pd.read_csv('Pf8-samples (1) (2).csv')
print(f"Raw shape: {df.shape}")

# Step 1: Drop QC-failed rows
df = df[df['qc_pass'] == True].copy()

# Step 2: Drop uninformative columns
df.drop(columns=['region', 'sample_id', 'site_id', 'qc_pass'], inplace=True)

# Step 3: Encode categorical columns
le = LabelEncoder()
for col in ['country', 'country_id', 'site']:
    df[col] = le.fit_transform(df[col].astype(str))

# Step 4: Map resistance labels
# sensitive=0, resistant=1, undetermined=-1 (unlabeled for semi-supervised learning)
resistance_map = {'sensitive': 0, 'resistant': 1, 'undetermined': -1}
for col in ['ARTresistant','CQresistant','MQresistant','PPQresistant','PYRresistant','SDXresistant']:
    df[col] = df[col].map(resistance_map).fillna(-1).astype(int)

# Save cleaned dataset
df.to_csv('Pf8_cleaned.csv', index=False)
print(f"Cleaned shape: {df.shape}")
print("Saved: Pf8_cleaned.csv")
