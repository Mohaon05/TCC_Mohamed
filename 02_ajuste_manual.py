import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 1. Carregamento e Preparação (Igual ao modelo base)
df = pd.read_csv('combined_with_3gram.csv') # Lembre-se de colocar o nome real do arquivo

df_train = df[(df['ID'] <= 11133) | ((df['ID'] >= 20000) & (df['ID'] <= 21022))]
df_test = df[((df['ID'] >= 12000) & (df['ID'] <= 12132)) | (df['ID'] >= 22000)]

colunas_para_ignorar = ['ID', 'filename', 'family', 'RG']

X_train = df_train.drop(columns=colunas_para_ignorar)
y_train = df_train['RG']
X_test = df_test.drop(columns=colunas_para_ignorar)
y_test = df_test['RG']

X_train = X_train.loc[:, (X_train != 0).any(axis=0)]
X_test = X_test[X_train.columns]

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test) 

# 2. AS ALTERAÇÕES MANUAIS COMEÇAM AQUI
# Mudamos o PCA para reter 99% da variância (antes era 0.95)
pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# Mudamos o Random Forest para 300 árvores (antes era 100)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf_model.fit(X_train_pca, y_train)
y_pred = rf_model.predict(X_test_pca)

# 3. Módulo de Salvamento de Resultados
resultado_texto = f"""
--- TESTE MANUAL ---
Configuração: PCA=0.95 | Arvores=100
Colunas após PCA: {X_train_pca.shape[1]}
Acurácia: {accuracy_score(y_test, y_pred):.4f}
Precisão: {precision_score(y_test, y_pred):.4f}
Recall:   {recall_score(y_test, y_pred):.4f}
F1-Score: {f1_score(y_test, y_pred):.4f}
Matriz:
{confusion_matrix(y_test, y_pred)}
----------------------------------------\n"""

# O parâmetro 'a' (append) adiciona o texto no final do arquivo sem apagar o que já existe
with open("historico_testes.txt", "a", encoding="utf-8") as arquivo:
    arquivo.write(resultado_texto)

print("Teste manual concluído! Resultados salvos em 'historico_testes.txt'.")