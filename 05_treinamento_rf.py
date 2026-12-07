import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("1. Carregando o dataset original (combined_without_3gram.csv)...")
df = pd.read_csv("combined_without_3gram.csv", skipinitialspace=True)
df.columns = df.columns.str.strip()

print("2. Separando Treino e Teste pelos IDs acadêmicos rigorosos...")
# Mantém a separação exata proposta pelos autores do dataset para evitar Data Leakage
df_train = df[((df['ID'] >= 10000) & (df['ID'] <= 11133)) | ((df['ID'] >= 20000) & (df['ID'] <= 21022))]
df_test = df[((df['ID'] >= 12000) & (df['ID'] <= 12132)) | ((df['ID'] >= 22000) & (df['ID'] <= 22384))]

print("3. Removendo colunas de identificação e isolando a matriz de features...")
colunas_para_remover = ['ID', 'filename', 'family', 'RG']

X_train = df_train.drop(columns=[col for col in colunas_para_remover if col in df_train.columns])
y_train = df_train['RG']

X_test = df_test.drop(columns=[col for col in colunas_para_remover if col in df_test.columns])
y_test = df_test['RG']

print(f"Dados de Treino: {X_train.shape[0]} amostras")
print(f"Dados de Teste: {X_test.shape[0]} amostras")
print(f"Total de características (features) analisadas pela IA: {X_train.shape[1]}")

print("\n4. Treinando o modelo Random Forest com a matriz completa...")
rf_model = RandomForestClassifier(
    n_estimators=500, 
    max_depth=10, 
    min_samples_leaf=1, 
    class_weight='balanced', 
    random_state=42
)
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)

print("\n--- RESULTADOS REAIS E CIENTIFICAMENTE VALIDADOS ---")
print(f"Acurácia Geral: {accuracy_score(y_test, y_pred):.4f}")
print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred, target_names=["Goodware (0)", "Ransomware (1)"]))

print("Matriz de Confusão:")
print(confusion_matrix(y_test, y_pred))

#print("\n5. Salvando o modelo definitivo...")
#joblib.dump(rf_model, 'modelo_random_forest_tcc.pkl')
#print("Modelo salvo com sucesso como 'modelo_random_forest_tcc.pkl'!")