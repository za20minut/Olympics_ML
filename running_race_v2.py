import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt


df = pd.read_csv('results.csv', on_bad_lines='skip')

def convert_result(val):
    try:
        val = str(val).strip()
        if ':' in val:
            parts = val.split(':')
            if len(parts) == 2: return float(parts[0]) * 60 + float(parts[1])
            elif len(parts) == 3: return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        return float(val)
    except: return np.nan

df['Result_Float'] = df['Result'].apply(convert_result)
df = df.dropna(subset=['Result_Float', 'Year', 'Nationality', 'Location'])

event_name = '100M Men'
df = df[df['Event'] == event_name].copy()


df['Result_Scaled_By_Event'] = df.groupby('Event')['Result_Float'].transform(
    lambda x: (x - x.mean()) / x.std() if len(x) > 1 else 0
)


le_nat = LabelEncoder()
le_loc = LabelEncoder()
df['Nat_ID'] = le_nat.fit_transform(df['Nationality'])
df['Loc_ID'] = le_loc.fit_transform(df['Location'])


features = ['Year', 'Result_Scaled_By_Event', 'Nat_ID', 'Loc_ID']
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Type_Cluster'] = kmeans.fit_predict(X_scaled)


plt.figure(figsize=(12, 8))
scatter = plt.scatter(df['Year'], df['Result_Scaled_By_Event'], 
                    c=df['Type_Cluster'], cmap='Set1', alpha=0.6)

plt.title('Typy Biegaczy Olimpijskich (Multidyscyplinarne)', fontsize=14)
plt.xlabel('Rok', fontsize=12)
plt.ylabel('Wynik względny (im niżej, tym lepiej na tle swojej dyscypliny)', fontsize=12)
plt.colorbar(label='Typ (Klaster)')
plt.grid(True, alpha=0.3)
plt.show()


for i in range(3):
    cluster_group = df[df['Type_Cluster'] == i]
    top_nations = cluster_group['Nationality'].value_counts().head(3).index.tolist()
    avg_year = int(cluster_group['Year'].mean())
    print(f"\n--- TYP {i} ---")
    print(f"Główne nacje: {', '.join(top_nations)}")
    print(f"Średni okres: okolice roku {avg_year}")
    print(f"Liczba zawodników: {len(cluster_group)}")
    examples = cluster_group.sample(min(3, len(cluster_group)))[['Name', 'Event', 'Year', 'Result']].values
    
    print(f"  - Przykładowi zawodnicy:")
    for name, event, year, res in examples:
        print(f"    * {name} ({event}, {year}) - Wynik: {res}")
    print("-" * 50)