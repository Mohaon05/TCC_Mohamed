import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ---------------------------------------------------------
# 1. CARREGAMENTO E DIVISÃO DOS DADOS
# ---------------------------------------------------------
# Carregue o arquivo CSV combinado que você baixou
df = pd.read_csv('combined_without_3gram.csv')

# Imprime as primeiras 15 colunas do seu arquivo para vermos os nomes reais
#print(df.columns.tolist()[:15])

# Conforme o dataset, a divisão oficial é feita pelas faixas de 'ID':
# Treino: Goodware (10000 a 11133) e Ransomware (20000 a 21022)
# Teste: Goodware (12000 a 12132) e Ransomware (22000 a 22384)

# Filtrando o conjunto de Treinamento
df_train = df[(df['ID'] <= 11133) | ((df['ID'] >= 20000) & (df['ID'] <= 21022))]

# Filtrando o conjunto de Teste
df_test = df[((df['ID'] >= 12000) & (df['ID'] <= 12132)) | (df['ID'] >= 22000)]

print(f"Amostras de Treino: {df_train.shape[0]}")
print(f"Amostras de Teste: {df_test.shape[0]}")

# ---------------------------------------------------------
# 2. SEPARAÇÃO DAS CARACTERÍSTICAS (X) E RÓTULO (y)
# ---------------------------------------------------------
# A imagem mostra que 'GR' é a classe alvo (0 ou 1)
# Precisamos remover colunas que não são atributos estáticos para não confundir o modelo
colunas_para_ignorar = ['ID', 'filename', 'family', 'RG']

X_train = df_train.drop(columns=colunas_para_ignorar)
y_train = df_train['RG']

X_test = df_test.drop(columns=colunas_para_ignorar)
y_test = df_test['RG']

# Importante: No passo 2 da descrição da imagem, os autores alertam que 
# algumas features existem APENAS no teste. É recomendável remover colunas com valor 0 no treino.
# (Mantendo apenas as colunas que têm alguma variação no conjunto de treino)
X_train = X_train.loc[:, (X_train != 0).any(axis=0)]
# Garantimos que o teste tenha exatamente as mesmas colunas do treino
X_test = X_test[X_train.columns]

# ---------------------------------------------------------
# 3. PRÉ-PROCESSAMENTO: PADRONIZAÇÃO
# ---------------------------------------------------------
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test) 

# ---------------------------------------------------------
# 4. REDUÇÃO DE DIMENSIONALIDADE: PCA
# ---------------------------------------------------------
pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print(f"\nColunas após filtro de zeros: {X_train.shape[1]} | Após PCA: {X_train_pca.shape[1]}")

# ---------------------------------------------------------
# 5. TREINAMENTO: RANDOM FOREST
# ---------------------------------------------------------
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf_model.fit(X_train_pca, y_train)

# ---------------------------------------------------------
# 6. AVALIAÇÃO
# ---------------------------------------------------------
y_pred = rf_model.predict(X_test_pca)

print("\n--- RESULTADOS FINAIS ---")
print(f"Acurácia:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precisão:  {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f} <-- Prioridade")
print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}\n")

print("--- Matriz de Confusão ---")
print(confusion_matrix(y_test, y_pred))