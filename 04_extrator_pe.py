import pefile
import os
import csv

pasta_benignos = r"C:\TCC\amostras_benignas"
arquivo_csv = "meu_dataset_benigno_robusto.csv"

# Atualizamos o cabeçalho com as novas características
cabecalho = [
    'filename', 
    'RG', 
    'NumberOfSections', 
    'MeanEntropy', 
    'SizeOfImage', 
    'DllCharacteristics', 
    'Characteristics'
]

# Abre o arquivo CSV para escrita
with open(arquivo_csv, mode='w', newline='', encoding='utf-8') as arquivo:
    escritor_csv = csv.writer(arquivo)
    escritor_csv.writerow(cabecalho)
    
    for nome_arquivo in os.listdir(pasta_benignos):
        if nome_arquivo.lower().endswith(('.exe', '.paf')):
            caminho_completo = os.path.join(pasta_benignos, nome_arquivo)
            
            try:
                pe = pefile.PE(caminho_completo)
                
                # 1. Número de Seções e Características Básicas
                num_secoes = pe.FILE_HEADER.NumberOfSections
                characteristics = pe.FILE_HEADER.Characteristics
                
                # 2. Características do Cabeçalho Opcional
                size_of_image = pe.OPTIONAL_HEADER.SizeOfImage
                dll_characteristics = pe.OPTIONAL_HEADER.DllCharacteristics
                
                # 3. Entropia Média
                soma_entropia = 0.0
                for section in pe.sections:
                    soma_entropia += section.get_entropy()
                
                entropia_media = soma_entropia / num_secoes if num_secoes > 0 else 0
                
                # Grava a linha completa no CSV (RG = 0 para Benignos)
                escritor_csv.writerow([
                    nome_arquivo, 
                    0, 
                    num_secoes, 
                    round(entropia_media, 4),
                    size_of_image,
                    dll_characteristics,
                    characteristics
                ])
                
            except Exception as e:
                pass # Ignora silenciosamente arquivos corrompidos

print(f"Sucesso! O arquivo '{arquivo_csv}' foi gerado com as novas características.")