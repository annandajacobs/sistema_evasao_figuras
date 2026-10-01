"""
Script de avaliação do módulo de reconhecimento facial
"""

import os
import time

from reconhecimento_facial.cadastro import extrair_encoding_de_imagem
from reconhecimento_facial.database import carregar_encodings
from reconhecimento_facial.reconhecimento import identificar_estudante


def avaliar_precisao(diretorio_imagens_teste: str, tolerancia: float = 0.6) -> dict:
    banco = carregar_encodings()
    encodings_conhecidos, ids_conhecidos = [], []
    for id_estudante, lista in banco.items():
        for enc in lista:
            encodings_conhecidos.append(enc)
            ids_conhecidos.append(id_estudante)

    import numpy as np
    encodings_conhecidos = np.array(encodings_conhecidos)
    ids_conhecidos = np.array(ids_conhecidos)

    acertos, total, tempos = 0, 0, []

    for nome_arquivo in sorted(os.listdir(diretorio_imagens_teste)):
        if not nome_arquivo.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        id_esperado = int(nome_arquivo.split("_")[0])
        caminho = os.path.join(diretorio_imagens_teste, nome_arquivo)

        inicio = time.time()
        encoding = extrair_encoding_de_imagem(caminho)
        tempos.append(time.time() - inicio)

        total += 1
        if encoding is None:
            continue

        id_previsto = identificar_estudante(encoding, encodings_conhecidos, ids_conhecidos, tolerancia)
        if id_previsto == id_esperado:
            acertos += 1

    precisao = acertos / total if total else 0.0
    fps_medio = 1 / (sum(tempos) / len(tempos)) if tempos else 0.0

    resultado = {
        "total_imagens_teste": total,
        "acertos": acertos,
        "precisao": round(precisao, 4),
        "fps_medio_extracao": round(fps_medio, 2),
    }
    print(f"[AVALIAÇÃO] {resultado}")
    return resultado


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Uso: python avaliacao.py <diretorio_imagens_teste>")
        sys.exit(1)
    avaliar_precisao(sys.argv[1])
