import pefile
import os
import csv

pasta_benignos = r"C:\TCC\amostras_benignas"
arquivo_csv = "meu_dataset_benigno_3.csv"

# 1. Definimos a nossa lista de "Strings Suspeitas" (APIs de Criptografia, Evasão e Manipulação de Arquivos)
STRINGS_SUSPEITAS = [
    b'CryptAcquireContextA', b'CryptAcquireContextW', b'CryptEncrypt', 
    b'IsDebuggerPresent', b'VirtualAllocEx', b'WriteProcessMemory', 
    b'DeleteFileA', b'DeleteFileW'
]

cabecalho = [
    'filename', 
    'RG', 
    'NumberOfSections', 
    'MeanEntropy', 
    'SizeOfImage', 
    'DllCharacteristics', 
    'Characteristics', 
    'SuspiciousStringsCount'
]

print("Iniciando a extração de características (incluindo Strings Suspeitas)...")

with open(arquivo_csv, mode='w', newline='', encoding='utf-8') as arquivo:
    escritor_csv = csv.writer(arquivo)
    escritor_csv.writerow(cabecalho)
    
    for nome_arquivo in os.listdir(pasta_benignos):
        if nome_arquivo.lower().endswith(('.exe', '.paf')):
            caminho_completo = os.path.join(pasta_benignos, nome_arquivo)
            
            try:
                # O parâmetro fast_load=False garante que ele leia a tabela de importações (strings)
                pe = pefile.PE(caminho_completo, fast_load=False)
                
                num_secoes = pe.FILE_HEADER.NumberOfSections
                characteristics = pe.FILE_HEADER.Characteristics
                size_of_image = pe.OPTIONAL_HEADER.SizeOfImage
                dll_characteristics = pe.OPTIONAL_HEADER.DllCharacteristics
                
                soma_entropia = 0.0
                for section in pe.sections:
                    soma_entropia += section.get_entropy()
                entropia_media = soma_entropia / num_secoes if num_secoes > 0 else 0
                
                # 2. Contagem das Strings Suspeitas
                contagem_suspeitas = 0
                if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
                    for entrada in pe.DIRECTORY_ENTRY_IMPORT:
                        for importacao in entrada.imports:
                            if importacao.name and importacao.name in STRINGS_SUSPEITAS:
                                contagem_suspeitas += 1
                
                # Grava a linha no CSV
                escritor_csv.writerow([
                    nome_arquivo, 0, num_secoes, round(entropia_media, 4),
                    size_of_image, dll_characteristics, characteristics,
                    contagem_suspeitas
                ])
                
            except Exception as e:
                pass 

print(f"Sucesso! O arquivo '{arquivo_csv}' foi gerado.")