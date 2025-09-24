import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Carregar os dados
df = pd.read_csv("tickets de suporte.csv")

# Exploração inicial
print(df.info())
print(df.describe(include='all').T)

# Contagem por prioridade
print(df['priority'].value_counts())
sns.countplot(data=df, x='priority', order=['low', 'medium', 'high', 'critical'])
plt.title('Contagem de Tickets por Prioridade')
plt.show()

# Histogramas
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df['downtime_min'].dropna(), ax=axes[0], kde=False)
axes[0].set_title('Downtime (min)')
sns.histplot(df['error_rate_pct'].dropna(), ax=axes[1], kde=False)
axes[1].set_title('Error Rate (%)')
sns.histplot(df['description_length'].dropna(), ax=axes[2], kde=False)
axes[2].set_title('Description Length')
plt.show()

# Boxplot downtime por prioridade
sns.boxplot(data=df, x='priority', y='downtime_min', order=['low', 'medium', 'high', 'critical'])
plt.yscale('symlog')
plt.title('Downtime por Prioridade')
plt.show()

# Tratar valores ausentes
df['downtime_min'] = df['downtime_min'].fillna(0)  # Preencher downtime_min com 0
df['description_length'] = df['description_length'].fillna(0)  # Preencher description_length com 0

# Normalizar strings (remover espaços e padronizar para minúsculas)
df['priority'] = df['priority'].str.strip().str.lower()

# Criar variáveis derivadas
df['incident_rate_per_user'] = df['past_90d_incidents'] / df['org_users'].replace({0: 1})  # Evitar divisão por zero
df['critical_impact_flag'] = df[['payment_impact_flag', 'security_incident_flag', 'data_loss_flag']].any(axis=1).astype(int)
df['has_long_description'] = (df['description_length'] > 300).astype(int)

# Exibir as primeiras linhas para verificar as alterações
print(df.head())

# Mediana do downtime por prioridade
print("\nMediana de downtime por prioridade:")
print(df.groupby('priority')['downtime_min'].median())

# Tabela de contingência: prioridade x customer_tier (em %)
print("\nDistribuição de prioridade por customer_tier (%):")
ct = pd.crosstab(df['priority'], df['customer_tier'], normalize='columns') * 100
print(ct)

# Boxplot de downtime por região (top 6 regiões)
top_regions = df['region'].value_counts().nlargest(6).index
plt.figure(figsize=(10,5))
sns.boxplot(data=df[df['region'].isin(top_regions)], x='region', y='downtime_min')
plt.xticks(rotation=45)
plt.title('Downtime por Região (top 6)')
plt.show()

# Barplot: proporção de tickets críticos por customer_tier
plt.figure(figsize=(7,4))
sns.barplot(
    x='customer_tier',
    y='critical_impact_flag',
    data=df,
    estimator='mean'
)
plt.title('Proporção de Tickets com Impacto Crítico por Customer Tier')
plt.ylabel('Proporção')
plt.show()

# Heatmap de correlação entre variáveis numéricas
plt.figure(figsize=(8,6))
corr = df[['downtime_min','error_rate_pct','incident_rate_per_user','description_length']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlação entre Variáveis Numéricas')
plt.show()

# (Opcional) Clustering simples
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

features = df[['downtime_min','error_rate_pct','incident_rate_per_user']].fillna(0)
scaler = StandardScaler()
X = scaler.fit_transform(features)
kmeans = KMeans(n_clusters=3, random_state=42).fit(X)
df['cluster'] = kmeans.labels_

# Distribuição de prioridade por cluster (%)
print("\nDistribuição de prioridade por cluster (%):")
print(pd.crosstab(df['cluster'], df['priority'], normalize='index')*100)
