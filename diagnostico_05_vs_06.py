import os
import math
import warnings
import joblib
import numpy as np
import pandas as pd
import pefile

warnings.filterwarnings("ignore")

BASE_DIR = r"C:\TCC"
CSV_PATH = os.path.join(BASE_DIR, "combined_without_3gram.csv")
ARQUIVO_MODELO = os.path.join(BASE_DIR, ".pkl", "modelo_random_forest_tcc.pkl")
ARQUIVO_SCALER = os.path.join(BASE_DIR, ".pkl", "scaler_params_regra3.pkl")
PASTA_MALWARE = os.path.join(BASE_DIR, "dataset", "Ransomware_Test", "rans_test")
PASTA_BENIGNO = os.path.join(BASE_DIR, "dataset", "amostras_benignas_teste")

df = pd.read_csv(CSV_PATH, skipinitialspace=True)
df.columns = df.columns.str.strip()
colunas_ignorar = ['ID', 'filename', 'family', 'RG', 'clean_name']
colunas = [c for c in df.columns if c not in colunas_ignorar]

nomes_limpos = df['filename'].astype(str).str.strip().str.lower()
mapa_csv = dict(zip(nomes_limpos, df.to_dict('records')))

modelo = joblib.load(ARQUIVO_MODELO)
scaler = joblib.load(ARQUIVO_SCALER)
min_vals = scaler['min'].reindex(colunas, fill_value=0.0).values.astype(float)
max_vals = scaler['max'].reindex(colunas, fill_value=1.0).values.astype(float)
den = np.where((max_vals - min_vals) == 0, 1.0, (max_vals - min_vals))

def calc_entropia(data):
    if not data:
        return 0.0
    arr = np.frombuffer(data, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    probs = counts[counts > 0] / len(arr)
    return float(-np.sum(probs * np.log2(probs)))

def extrair_atual(caminho):
    features = {col: 0.0 for col in colunas}
    pe = pefile.PE(caminho, fast_load=False)
    for h in ['DOS_HEADER', 'FILE_HEADER', 'OPTIONAL_HEADER']:
        if hasattr(pe, h):
            obj = getattr(pe, h)
            for c in colunas:
                if hasattr(obj, c):
                    features[c] = float(getattr(obj, c, 0))
    if hasattr(pe, 'OPTIONAL_HEADER') and hasattr(pe.OPTIONAL_HEADER, 'DATA_DIRECTORY'):
        for d in pe.OPTIONAL_HEADER.DATA_DIRECTORY:
            nome_dir = d.name.replace('IMAGE_DIRECTORY_ENTRY_', '')
            col_va, col_size = f'{nome_dir}_VA', f'{nome_dir}_Size'
            if col_va in features: features[col_va] = float(d.VirtualAddress)
            if col_size in features: features[col_size] = float(d.Size)
    if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
        for e in pe.DIRECTORY_ENTRY_IMPORT:
            dll = e.dll.decode('utf-8', 'ignore').lower() if e.dll else ''
            if dll in features: features[dll] = 1.0
            for imp in e.imports:
                api = imp.name.decode('utf-8', 'ignore').lower() if imp.name else ''
                if api in features: features[api] = 1.0
    for s in pe.sections:
        sec = s.Name.decode('utf-8', 'ignore').rstrip('\x00')
        if sec in features:
            sec_data = s.get_data()
            features[sec] = round(calc_entropia(sec_data) / 8.0, 6) if sec_data else 0.0
    with open(caminho, 'rb') as f:
        data = f.read()
        if data and 'Total' in features:
            features['Total'] = round(calc_entropia(data), 4)
    pe.close()
    return np.array([features[c] for c in colunas], dtype=float)

def coletar_pares(pasta, limite=30):
    pares = []
    for root, _, files in os.walk(pasta):
        for f in files:
            fc = f.strip().lower()
            if fc in mapa_csv:
                pares.append((os.path.join(root, f), mapa_csv[fc]))
                if len(pares) >= limite:
                    return pares
    return pares

pares = coletar_pares(PASTA_MALWARE, 30) + coletar_pares(PASTA_BENIGNO, 30)
print(f"Amostras pareadas para diagnostico: {len(pares)}")

mat_csv = []
mat_disco = []
divergencias_pred = 0

for idx, (caminho, row) in enumerate(pares):
    vec_csv = np.array([float(row[c]) for c in colunas], dtype=float)
    vec_raw = extrair_atual(caminho)
    vec_norm = np.clip((vec_raw - min_vals) / den, 0.0, 1.0)
    mat_csv.append(vec_csv)
    mat_disco.append(vec_norm)

    p_csv = modelo.predict(vec_csv.reshape(1, -1))[0]
    p_dis = modelo.predict(vec_norm.reshape(1, -1))[0]
    if p_csv != p_dis:
        divergencias_pred += 1

mat_csv = np.array(mat_csv)
mat_disco = np.array(mat_disco)
mae = np.mean(np.abs(mat_disco - mat_csv), axis=0)
imp = modelo.feature_importances_
impacto = imp * mae

top_idx = np.argsort(impacto)[::-1][:25]
print(f"\nPredicoes divergentes (CSV vs Disco) na amostra: {divergencias_pred}/{len(pares)}")
print("\nTOP 25 COLUNAS COM MAIOR IMPACTO NA DIVERGENCIA (Importancia x Erro):")
print(f"{'Coluna':<32} | {'Imp':>6} | {'MAE':>6} | {'MedCSV':>6} | {'MedDsc':>6} | {'MinSc':>8} | {'MaxSc':>10}")
print("-" * 92)
for i in top_idx:
    print(f"{colunas[i]:<32} | {imp[i]:>6.4f} | {mae[i]:>6.4f} | {mat_csv[:,i].mean():>6.3f} | {mat_disco[:,i].mean():>6.3f} | {min_vals[i]:>8.2f} | {max_vals[i]:>10.2f}")