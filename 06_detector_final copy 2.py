import os
import re
import sys
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import pefile

warnings.filterwarnings("ignore")

# -------------------------------------------------------------------------
# CAMINHOS ADAPTADOS À ESTRUTURA DE PASTAS
# -------------------------------------------------------------------------
BASE_DIR = r"C:\TCC"
PASTA_TXT = os.path.join(BASE_DIR, ".txt")

ARQUIVO_MODELO = os.path.join(BASE_DIR, ".pkl", "modelo_random_forest_tcc.pkl")
ARQUIVO_SCALER = os.path.join(BASE_DIR, ".pkl", "scaler_params_regra3.pkl")
ARQUIVO_CSV_BASE = os.path.join(BASE_DIR, "combined_without_3gram.csv")

DIRETORIO_TESTE = os.path.join(BASE_DIR, "dataset", "amostras_benignas_teste")
#DIRETORIO_TESTE = os.path.join(BASE_DIR, "dataset", "Ransomware_Test", "rans_test")

ARQUIVO_SAIDA = os.path.join(PASTA_TXT, "relatorio_final_benigno_ia.txt")
#ARQUIVO_SAIDA = os.path.join(PASTA_TXT, "relatorio_final_malware_ia.txt")

os.makedirs(PASTA_TXT, exist_ok=True)


def calcular_entropia(data):
    """Calcula a entropia de Shannon via vetorização NumPy"""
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


def carregar_template_colunas(csv_path):
    """Lê apenas o cabeçalho do CSV original para replicar a estrutura exata do treino"""
    try:
        df_template = pd.read_csv(csv_path, nrows=0, skipinitialspace=True)
        colunas_ignorar = ['ID', 'filename', 'family', 'RG', 'clean_name']
        return [
            c.strip() for c in df_template.columns if c.strip() not in colunas_ignorar
        ]
    except FileNotFoundError:
        print(f"Erro: O arquivo base '{csv_path}' não foi encontrado.")
        sys.exit(1)


colunas_modelo = carregar_template_colunas(ARQUIVO_CSV_BASE)

try:
    scaler_params = joblib.load(ARQUIVO_SCALER)
    min_vals = scaler_params['min'].reindex(colunas_modelo, fill_value=0.0).to_numpy(dtype=np.float64)
    max_vals = scaler_params['max'].reindex(colunas_modelo, fill_value=1.0).to_numpy(dtype=np.float64)
    denominador = np.where((max_vals - min_vals) == 0, 1.0, (max_vals - min_vals))
except FileNotFoundError:
    print(f"[-] Erro: O arquivo '{ARQUIVO_SCALER}' não foi encontrado.")
    print("[-] Execute primeiro o script 'scaler_regra_de_tres.py'.")
    sys.exit(1)


def extrair_features_pe(caminho_arquivo, colunas_alvo):
    """Extrai as 1567 características estáticas do executável PE em disco"""
    features = {col: 0.0 for col in colunas_alvo}

    try:
        pe = pefile.PE(caminho_arquivo, fast_load=False)

        # 1. Cabeçalhos (DOS, FILE, OPTIONAL)
        for header_name in ['DOS_HEADER', 'FILE_HEADER', 'OPTIONAL_HEADER']:
            if hasattr(pe, header_name):
                header_obj = getattr(pe, header_name)
                for col in colunas_alvo:
                    if hasattr(header_obj, col):
                        features[col] = float(getattr(header_obj, col, 0))

        # 2. Data Directories
        if hasattr(pe, 'OPTIONAL_HEADER') and hasattr(pe.OPTIONAL_HEADER, 'DATA_DIRECTORY'):
            for diretory in pe.OPTIONAL_HEADER.DATA_DIRECTORY:
                nome_dir = diretory.name.replace('IMAGE_DIRECTORY_ENTRY_', '')
                col_va = f'{nome_dir}_VA'
                col_size = f'{nome_dir}_Size'
                if col_va in features:
                    features[col_va] = float(diretory.VirtualAddress)
                if col_size in features:
                    features[col_size] = float(diretory.Size)

        # 3. Import Address Table (DLLs e APIs)
        if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
            for entrada in pe.DIRECTORY_ENTRY_IMPORT:
                dll_nome = entrada.dll.decode('utf-8', 'ignore').lower() if entrada.dll else ''
                if dll_nome in features:
                    features[dll_nome] = 1.0
                for imp in entrada.imports:
                    if imp.name:
                        raw_api = imp.name.decode('utf-8', 'ignore')
                        api_nome = normalizar_nome_api(raw_api, features)
                        if api_nome in features:
                            features[api_nome] = 1.0

        # 4. Seções PE (entropia normalizada pelo teto teórico de 8,0 bits)
        for section in pe.sections:
            sec_nome = section.Name.decode('utf-8', 'ignore').rstrip('\x00').strip().lower()
            if sec_nome in features:
                sec_data = section.get_data()
                features[sec_nome] = round(calcular_entropia(sec_data) / 8.0, 6) if sec_data else 0.0

        # 5. Entropias Globais (Total, Header e Overlay)
        with open(caminho_arquivo, 'rb') as f:
            data = f.read()

        if data and 'Total' in features:
            features['Total'] = round(calcular_entropia(data), 4)

        if data and 'Header' in features and hasattr(pe, 'OPTIONAL_HEADER'):
            tam_header = int(getattr(pe.OPTIONAL_HEADER, 'SizeOfHeaders', 0))
            if 0 < tam_header <= len(data):
                features['Header'] = round(calcular_entropia(data[:tam_header]) / 8.0, 6)

        if 'Overlay' in features:
            overlay_data = pe.get_overlay()
            if overlay_data:
                features['Overlay'] = round(calcular_entropia(overlay_data) / 8.0, 6)

        pe.close()
        return np.array([features[col] for col in colunas_alvo], dtype=np.float64)

    except Exception:
        return None


if __name__ == '__main__':
    print('[*] Iniciando a Triagem Estática Definitiva...')
    print(f'[*] Template carregado com {len(colunas_modelo)} características (features).')

    try:
        tamanho_modelo_mb = os.path.getsize(ARQUIVO_MODELO) / (1024 * 1024)
        modelo_rf = joblib.load(ARQUIVO_MODELO)
    except FileNotFoundError:
        print(f"Erro: Modelo preditivo '{ARQUIVO_MODELO}' não encontrado.")
        sys.exit(1)

    print(f'[*] Varrendo o diretório: {DIRETORIO_TESTE}')

    total_arquivos = 0
    arquivos_analisados = 0
    arquivos_invalidos = 0
    bloqueados = 0
    liberados = 0

    tempos_extracao = []
    tempos_normalizacao = []
    tempos_inferencia = []
    tempos_ciclo_total = []

    tempo_inicio_geral = time.perf_counter()

    with open(ARQUIVO_SAIDA, 'w', encoding='utf-8') as f_out:
        f_out.write('=== RELATÓRIO DO MOTOR DE MACHINE LEARNING ===\n\n')

        for root, _, files in os.walk(DIRETORIO_TESTE):
            for file_name in files:
                t0_ciclo = time.perf_counter()
                total_arquivos += 1
                caminho_completo = os.path.join(root, file_name)
                nome_pasta = os.path.basename(root)

                f_out.write('-' * 50 + '\n')
                f_out.write(f'[*] Analisando: {file_name}\n')
                f_out.write(f'[*] Origem: {nome_pasta}\n')

                t0_ext = time.perf_counter()
                vetor_features = extrair_features_pe(caminho_completo, colunas_modelo)
                t1_ext = time.perf_counter()

                if vetor_features is not None:
                    arquivos_analisados += 1
                    tempo_ext_ms = (t1_ext - t0_ext) * 1000
                    tempos_extracao.append(tempo_ext_ms)

                    # Normalização Min-Max vetorizada (Regra de Três)
                    t0_norm = time.perf_counter()
                    vetor_norm = np.nan_to_num((vetor_features - min_vals) / denominador, nan=0.0)
                    vetor_norm = np.clip(vetor_norm, 0.0, 1.0).reshape(1, -1)
                    df_normalizado = pd.DataFrame(vetor_norm, columns=colunas_modelo)
                    t1_norm = time.perf_counter()

                    tempo_norm_ms = (t1_norm - t0_norm) * 1000
                    tempos_normalizacao.append(tempo_norm_ms)

                    t0_inf = time.perf_counter()
                    predicao = modelo_rf.predict(df_normalizado)[0]
                    t1_inf = time.perf_counter()

                    tempo_inf_ms = (t1_inf - t0_inf) * 1000
                    tempos_inferencia.append(tempo_inf_ms)

                    if predicao == 1:
                        f_out.write('>>> VEREDICTO FINAL: [ RANSOMWARE ] DETECTADO PELA IA <<<\n')
                        f_out.write('>>> AÇÃO: BLOQUEAR EXECUÇÃO <<<\n')
                        bloqueados += 1
                    else:
                        f_out.write('>>> VEREDICTO FINAL: [ SEGURO ] Goodware legítimo. <<<\n')
                        f_out.write('>>> AÇÃO: PERMITIR EXECUÇÃO <<<\n')
                        liberados += 1

                    f_out.write(
                        f'[*] Extração: {tempo_ext_ms:.2f} ms | Normalização: {tempo_norm_ms:.2f} ms | Inferência: {tempo_inf_ms:.2f} ms\n'
                    )
                else:
                    arquivos_invalidos += 1
                    f_out.write('>>> ERRO: Binário corrompido, formato ilegível ou não-PE. <<<\n')

                f_out.write('-' * 50 + '\n\n')
                print(f'Processado: {nome_pasta} / {file_name[:20]}...')

                t1_ciclo = time.perf_counter()
                tempos_ciclo_total.append((t1_ciclo - t0_ciclo) * 1000)

    tempo_fim_geral = time.perf_counter()
    tempo_total_segundos = tempo_fim_geral - tempo_inicio_geral

    media_ext_ms = sum(tempos_extracao) / len(tempos_extracao) if tempos_extracao else 0.0
    media_norm_ms = sum(tempos_normalizacao) / len(tempos_normalizacao) if tempos_normalizacao else 0.0
    media_inf_ms = sum(tempos_inferencia) / len(tempos_inferencia) if tempos_inferencia else 0.0
    latencia_pipeline_ms = media_ext_ms + media_norm_ms + media_inf_ms
    latencia_ciclo_ms = sum(tempos_ciclo_total) / len(tempos_ciclo_total) if tempos_ciclo_total else 0.0
    vazao_fps = arquivos_analisados / tempo_total_segundos if tempo_total_segundos > 0 else 0.0

    resumo_final = f"""
{"="*60}
              RESUMO CONSOLIDADO DA VARREDURA
{"="*60}
1. VOLUMETRIA E RESILIÊNCIA (SEÇÃO 6.2.2):
   - Total de arquivos encontrados no disco : {total_arquivos}
   - Binários válidos analisados pela IA    : {arquivos_analisados}
   - Arquivos corrompidos/inválidos/não-PE : {arquivos_invalidos}
   - Bloqueados (Ransomwares)               : {bloqueados} ({(bloqueados / arquivos_analisados * 100) if arquivos_analisados else 0:.2f}%)
   - Permitidos (Goodwares)                 : {liberados} ({(liberados / arquivos_analisados * 100) if arquivos_analisados else 0:.2f}%)

2. DESEMPENHO COMPUTACIONAL E EFICIÊNCIA (SEÇÃO 6.2.3):
   - Tamanho do modelo serializado (.pkl)   : {tamanho_modelo_mb:.2f} MB
   - Tempo total de varredura               : {tempo_total_segundos:.2f} segundos
   - Vazão de processamento                 : {vazao_fps:.2f} arquivos/segundo
   - Latência média do pipeline (3 fases)   : {latencia_pipeline_ms:.2f} ms
       * Extração estrutural (pefile/entropia): {media_ext_ms:.2f} ms
       * Normalização escalar (Regra de Três) : {media_norm_ms:.2f} ms
       * Inferência do modelo (.predict)      : {media_inf_ms:.2f} ms
   - Latência média total (c/ I/O de log)   : {latencia_ciclo_ms:.2f} ms
{"="*60}
Relatório detalhado exportado para: '{ARQUIVO_SAIDA}'
"""
    print(resumo_final)

    with open(ARQUIVO_SAIDA, 'a', encoding='utf-8') as f_out:
        f_out.write(resumo_final)