import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import GridSearchCV

# 1. Carregamento (Exatamente igual)
df = pd.read_csv('combined_with_3gram.csv') 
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

# Mantemos o PCA em 95% para não sobrecarregar a memória durante os testes em massa
pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# 2. CONFIGURAÇÃO DO GRID SEARCH
print("Iniciando bateria de testes. Isso pode levar alguns minutos...")

parametros_grid = {
    'n_estimators': [100, 300, 500],
    'max_depth': [None, 10, 20],
    'min_samples_leaf': [1, 2, 4],
    'class_weight': ['balanced']
}

rf_base = RandomForestClassifier(random_state=42)

# cv=3 significa que ele vai cruzar e validar os dados 3 vezes para cada combinação
grid_search = GridSearchCV(estimator=rf_base, param_grid=parametros_grid, 
                           scoring='recall', cv=3, n_jobs=-1, verbose=1)

grid_search.fit(X_train_pca, y_train)

# 3. Capturando o melhor modelo
melhor_rf = grid_search.best_estimator_
y_pred = melhor_rf.predict(X_test_pca)

# 4. Salvando os resultados da melhor máquina encontrada
resultado_texto = f"""
--- MELHOR MODELO (GRID SEARCH) ---
Melhores Parâmetros: {grid_search.best_params_}
Acurácia: {accuracy_score(y_test, y_pred):.4f}
Precisão: {precision_score(y_test, y_pred):.4f}
Recall:   {recall_score(y_test, y_pred):.4f}
F1-Score: {f1_score(y_test, y_pred):.4f}
Matriz:
{confusion_matrix(y_test, y_pred)}
----------------------------------------\n"""

with open("historico_testes.txt", "a", encoding="utf-8") as arquivo:
    arquivo.write(resultado_texto)

print(f"Bateria concluída! O melhor Recall foi salvo em 'historico_testes.txt'.")