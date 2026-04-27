import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

df = pd.read_csv('XAU_1d_data.csv', sep=';')
df['Date'] = pd.to_datetime(df['Date'], format='%Y.%m.%d %H:%M')
df = df.sort_values('Date').reset_index(drop=True)

train_df = df.tail(1000)
X = train_df[['Open', 'High', 'Low', 'Close', 'Volume']]
y = train_df['Close'].shift(-1).fillna(train_df['Close'] * 1.0005)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = LinearRegression()
model.fit(X_scaled, y)
last_row_values = X.iloc[-1].values
forecast = []
volatility = df['Close'].pct_change().tail(100).std()
np.random.seed(42)
current_features = last_row_values.copy()
for i in range(100):
    feat_df = pd.DataFrame([current_features], columns=['Open', 'High', 'Low', 'Close', 'Volume'])
    feat_scaled = scaler.transform(feat_df)
    pred = model.predict(feat_scaled)[0]
    noise = pred * np.random.normal(0, volatility)
    final_pred = pred + noise
    forecast.append(final_pred)
    current_features = np.array([
        final_pred,
        final_pred + (final_pred * 0.005),
        final_pred - (final_pred * 0.005),
        final_pred,
        last_row_values[4]
    ]) * 1.0002

future_dates = pd.date_range(start=df['Date'].iloc[-1] + pd.Timedelta(days=1), periods=100, freq='B')
plt.figure(figsize=(12, 6))
plt.plot(df['Date'].tail(150), df['Close'].tail(150), label='Тарихи деректер (Actual)', color='#1f77b4', linewidth=2)
plt.plot(future_dates, forecast, label='Болжам (100-day Forecast)', color='#ff7f0e', linestyle='--', linewidth=2)
plt.title('Алтын бағасының болжамы (XAU/USD)', fontsize=14, fontweight='bold')
plt.xlabel('Уақыт (Date)')
plt.ylabel('Бағасы (USD)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('Final_Realistic_Plot.png')
plt.show()
df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
df_clf = df.dropna()
X_clf = df_clf[['Open', 'High', 'Low', 'Close', 'Volume']]
y_clf = df_clf['Target']

X_train, X_temp, y_train, y_temp = train_test_split(
    X_clf, y_clf, test_size=0.4, random_state=42, stratify=y_clf
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)
print(f"Train: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")
print(f"Train баланс — 0: {sum(y_train==0)}, 1: {sum(y_train==1)}")
print(f"Val баланс   — 0: {sum(y_val==0)}, 1: {sum(y_val==1)}")
print(f"Test баланс  — 0: {sum(y_test==0)}, 1: {sum(y_test==1)}")
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (name, y_part) in zip(axes, [('Train (60%)', y_train), ('Validation (20%)', y_val), ('Test (20%)', y_test)]):
    counts = y_part.value_counts().sort_index()
    ax.bar(['Төмен (0)', 'Жоғары (1)'], counts.values, color=['#e74c3c', '#2ecc71'])
    ax.set_title(name, fontweight='bold')
    ax.set_ylabel('Үлгілер саны')
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
plt.suptitle('60-20-20 оқыту', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('Split_Balance.png')
plt.show()
rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train, y_train)
print("\nValidation нәтижесі:")
print(classification_report(y_val, rf.predict(X_val)))
print("Test нәтижесі:")
print(classification_report(y_test, rf.predict(X_test)))
plt.figure(figsize=(10, 5))
importances = rf.feature_importances_
feat_names = X_clf.columns
indices = np.argsort(importances)
plt.barh(range(len(indices)), importances[indices], color='mediumseagreen', align='center')
plt.yticks(range(len(indices)), [feat_names[i] for i in indices])
plt.title('Классификация: Маңызды факторлар (Feature Importance)', fontsize=12, fontweight='bold')
plt.xlabel('Маңыздылық деңгейі')
plt.tight_layout()
plt.savefig('Classification_Importance.png')
plt.show()

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
X_cluster = scaler.fit_transform(df[['Close', 'Volume']])
df['Cluster'] = kmeans.fit_predict(X_cluster)

plt.figure(figsize=(10, 6))
scatter = plt.scatter(df['Close'], df['Volume'], c=df['Cluster'], cmap='viridis', alpha=0.5)
plt.title('Кластеризация: Нарық режимдері (Market Clusters)', fontsize=12, fontweight='bold')
plt.xlabel('Жабылу бағасы (Close)')
plt.ylabel('Сауда көлемі (Volume)')
plt.colorbar(scatter, label='Кластер нөмірі')
plt.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig('Clustering_Market.png')
plt.show()
