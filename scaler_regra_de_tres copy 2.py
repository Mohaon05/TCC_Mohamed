import os
import re
import pefile
import pandas as pd
import numpy as np
import joblib

BASE_DIR = r"C:\TCC"
CSV_PATH = os.path.join(BASE_DIR, "combined_without_3gram.csv")
PASTA_MALWARE = os.path.join(BASE_DIR, "dataset", "Ransomware_Test", "rans_test")

PASTA_PKL = os.path.join(BASE_DIR, ".pkl")
ARQUIVO_MODELO = os.path.join(PASTA_PKL, "modelo_random_forest_tcc.pkl")
ARQUIVO_SCALER_REGRA3 = os.path.join(PASTA_PKL, "scaler_params_regra3.pkl")


def calcular_entropia(data):
    if not data:
        return 0.0
    arr = np.frombuffer(data, dtype=np.uint8)
    contagem = np.bincount(arr, minlength=256)
    probs = contagem[contagem > 0] / arr.size
    return float(-np.sum(probs * np.log2(probs)))


def normalizar_nome_api(nome, features_dict):
    nome = nome.lower()
    if nome in features_dict:
        return nome
    sem_sufixo = re.sub(r'(ex|a|w)$', '', nome)
    if sem_sufixo in features_dict:
        return sem_sufixo
    sem_prefixo = re.sub(r'^(nt|zw)', '', sem_sufixo)
    if sem_prefixo in features_dict:
        return sem_prefixo
    return nome


print("[*] Carregando dataset e mapeando pares de dados...")
df = pd.read_csv(CSV_PATH, skipinitialspace=True)
df.columns = df.columns.str.strip()

colunas_ignorar = ['ID', 'filename', 'family', 'RG', 'clean_name']
colunas = [c for c in df.columns if c not in colunas_ignorar]

nomes_limpos = df['filename'].astype(str).str.strip().str.lower()
mapa_csv = dict(zip(nomes_limpos, df.to_dict('records')))


def extrair_bruto(caminho):
    features = {col: 0.0 for col in colunas}
    try:
        pe = pefile.PE(caminho, fast_load=False)

        # 1. Cabeçalhos PE
        for h in ['DOS_HEADER', 'FILE_HEADER', 'OPTIONAL_HEADER']:
            if hasattr(pe, h):
                obj = getattr(pe, h)
                for c in colunas:
                    if hasattr(obj, c):
                        features[c] = float(getattr(obj, c, 0))

        # 2. Data Directories
        if hasattr(pe, 'OPTIONAL_HEADER') and hasattr(pe.OPTIONAL_HEADER, 'DATA_DIRECTORY'):
            for d in pe.OPTIONAL_HEADER.DATA_DIRECTORY:
                nome_dir = d.name.replace('IMAGE_DIRECTORY_ENTRY_', '')
                col_va = f'{nome_dir}_VA'
                col_size = f'{nome_dir}_Size'
                if col_va in features:
                    features[col_va] = float(d.VirtualAddress)
                if col_size in features:
                    features[col_size] = float(d.Size)

        # 3. Import Address Table (DLLs e APIs com normalização de variantes)
        if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
            for e in pe.DIRECTORY_ENTRY_IMPORT:
                dll = e.dll.decode('utf-8', 'ignore').lower() if e.dll else ''
                if dll in features:
                    features[dll] = 1.0
                for imp in e.imports:
                    if imp.name:
                        raw_api = imp.name.decode('utf-8', 'ignore')
                        api = normalizar_nome_api(raw_api, features)
                        if api in features:
                            features[api] = 1.0

        # 4. Seções PE (em minúsculo para casar com upx1, code, etc.)
        for s in pe.sections:
            sec = s.Name.decode('utf-8', 'ignore').rstrip('\x00').strip().lower()
            if sec in features:
                sec_data = s.get_data()
                features[sec] = round(calcular_entropia(sec_data) / 8.0, 6) if sec_data else 0.0

        # 5. Entropias Globais: Total (0..8 para escala), Header e Overlay (0..1)
        with open(caminho, 'rb') as f:
            d = f.read()

        if d and 'Total' in features:
            features['Total'] = round(calcular_entropia(d), 4)

        if d and 'Header' in features and hasattr(pe, 'OPTIONAL_HEADER'):
            tam_header = int(getattr(pe.OPTIONAL_HEADER, 'SizeOfHeaders', 0))
            if 0 < tam_header <= len(d):
                features['Header'] = round(calcular_entropia(d[:tam_header]) / 8.0, 6)

        if 'Overlay' in features:
            overlay_data = pe.get_overlay()
            if overlay_data:
                features['Overlay'] = round(calcular_entropia(overlay_data) / 8.0, 6)

        pe.close()
        return features
    except Exception:
        return None


amostras_pareadas = []
for root, _, files in os.walk(PASTA_MALWARE):
    for f in files:
        f_clean = f.strip().lower()
        if f_clean in mapa_csv:
            amostras_pareadas.append((os.path.join(root, f), mapa_csv[f_clean]))

print(f"[+] {len(amostras_pareadas)} arquivos físicos pareados com o CSV.")

dados_brutos = {c: [] for c in colunas}
dados_csv = {c: [] for c in colunas}

for caminho, linha in amostras_pareadas:
    feat = extrair_bruto(caminho)
    if feat is not None:
        for c in colunas:
            dados_brutos[c].append(feat[c])
            dados_csv[c].append(float(linha[c]))

# 2. Resolução da Regra de Três Direta priorizando pontos interiores (0 < y < 1)
min_regra3 = {}
max_regra3 = {}

for c in colunas:
    x = np.array(dados_brutos[c])
    y = np.array(dados_csv[c])

    if np.any((y > 0.0) & (y < 1.0)) or np.max(x) > 1.0:
        resolvido = False

        # Primeiro busca pares estritamente interiores (evita distorção por clipping em y=1.0)
        indices_int = np.where((y > 1e-6) & (y < 1.0 - 1e-6))[0]
        if len(indices_int) >= 2:
            melhor_dy = 0.0
            idx_a, idx_b = -1, -1
            for ii in range(len(indices_int)):
                for jj in range(ii + 1, len(indices_int)):
                    i, j = indices_int[ii], indices_int[jj]
                    dy = abs(y[j] - y[i])
                    dx = abs(x[j] - x[i])
                    if dy > melhor_dy and dx > 0:
                        melhor_dy = dy
                        idx_a, idx_b = i, j
            if melhor_dy > 1e-4:
                intervalo = (x[idx_b] - x[idx_a]) / (y[idx_b] - y[idx_a])
                x_min = x[idx_a] - (y[idx_a] * intervalo)
                min_regra3[c] = float(x_min)
                max_regra3[c] = float(x_min + intervalo)
                resolvido = True

        # Se não houver 2 pontos interiores distintos, usa todos os pontos
        if not resolvido:
            melhor_delta_y = 0.0
            idx_a, idx_b = -1, -1
            for i in range(len(x)):
                for j in range(i + 1, len(x)):
                    delta_y = abs(y[j] - y[i])
                    delta_x = abs(x[j] - x[i])
                    if delta_y > melhor_delta_y and delta_x > 0:
                        melhor_delta_y = delta_y
                        idx_a, idx_b = i, j

            if melhor_delta_y > 1e-4:
                intervalo = (x[idx_b] - x[idx_a]) / (y[idx_b] - y[idx_a])
                x_min = x[idx_a] - (y[idx_a] * intervalo)
                min_regra3[c] = float(x_min)
                max_regra3[c] = float(x_min + intervalo)
                resolvido = True

        if not resolvido:
            x0 = float(x[0]) if len(x) > 0 else 0.0
            y0 = float(y[0]) if len(y) > 0 else 0.0
            if y0 == 0.0:
                min_regra3[c] = x0
                max_regra3[c] = x0 + 1000.0
            elif y0 > 0.0:
                min_regra3[c] = 0.0
                max_regra3[c] = float(x0 / y0)
            else:
                min_regra3[c] = 0.0
                max_regra3[c] = 1.0
    else:
        min_regra3[c] = 0.0
        max_regra3[c] = 1.0

scaler_r3 = {
    'min': pd.Series(min_regra3),
    'max': pd.Series(max_regra3)
}

joblib.dump(scaler_r3, ARQUIVO_SCALER_REGRA3)
print(f"[+] Scaler atualizado salvo em: '{ARQUIVO_SCALER_REGRA3}'")

# 3. Avaliação imediata nos 385 binários de ransomware
print("\n[*] Avaliando predição com os limites calibrados...")
modelo = joblib.load(ARQUIVO_MODELO)
min_v = scaler_r3['min'].reindex(colunas, fill_value=0.0).to_numpy(dtype=np.float64)
max_v = scaler_r3['max'].reindex(colunas, fill_value=1.0).to_numpy(dtype=np.float64)
den = np.where((max_v - min_v) == 0, 1.0, (max_v - min_v))

bloqueios = 0
total = 0

for caminho, _ in amostras_pareadas:
    feat = extrair_bruto(caminho)
    if feat is not None:
        vec = np.array([feat[c] for c in colunas], dtype=np.float64)
        vec_norm = np.clip((vec - min_v) / den, 0.0, 1.0).reshape(1, -1)
        df_norm = pd.DataFrame(vec_norm, columns=colunas)
        if modelo.predict(df_norm)[0] == 1:
            bloqueios += 1
        total += 1

taxa = (bloqueios / total) * 100 if total > 0 else 0
print("=" * 60)
print("RESULTADO COM A REGRA DE TRÊS CORRIGIDA:")
print(f"Total de arquivos analisados : {total}")
print(f"Bloqueados (Ransomwares)    : {bloqueios} ({taxa:.2f}%)")
print(f"Evasões (Goodwares falsos)  : {total - bloqueios} ({100 - taxa:.2f}%)")
print("=" * 60)