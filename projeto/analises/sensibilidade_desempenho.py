"""Sensibilidade do mapa de condições ao poder discriminativo do desempenho (Seção 4.3).

Repete a grade completa variando a média do desempenho no grupo de evasão. O
valor 0,70 é o da grade principal; o grupo sem evasão fica sempre em 0,72.

Saída (em --saida): sensibilidade_desempenho.csv, com uma linha por média de
desempenho, tipo de pesos e formulação. As colunas neg, zero e pos agrupam os
efeitos pelo sinal de delta_a.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from analises.mapa_condicoes import (
    SEMENTES, diferencas_pareadas, executar_grade, resumir_celulas,
)
from gerador_grade import gerar_populacao_grade
from metricas import auc

MEDIAS_D_EVASAO = (0.70, 0.65, 0.60, 0.55)
SINAIS = {"neg": -1, "zero": 0, "pos": 1}


def auc_desempenho(d_evasao):
    """AUC média do desempenho sozinho, que não depende de delta_a nem de c_evasao."""
    valores = []
    for seed in SEMENTES:
        df = gerar_populacao_grade(np.random.default_rng(seed), 0.0, 0.50, d_evasao=d_evasao)
        valores.append(auc(df["y"], 1 - df["d"]))
    return float(np.mean(valores))


def avaliar(d_evasao):
    replicas, _ = executar_grade(d_evasao)
    mapa = resumir_celulas(diferencas_pareadas(replicas))
    auc_d = auc_desempenho(d_evasao)
    linhas = []
    for (pesos, formulacao), g in mapa.groupby(["pesos", "formulacao"]):
        ganho = g["regime"] == "ganho"
        linha = {
            "d_evasao": d_evasao, "auc_desempenho": auc_d,
            "pesos": pesos, "formulacao": formulacao,
            "ganho": int(ganho.sum()), "neutro": int((g["regime"] == "neutro").sum()),
            "perda": int((g["regime"] == "perda").sum()),
            "ganhos_delta_a_nao_negativo": int((ganho & (g["delta_a"] >= 0)).sum()),
        }
        for medida in ("delta_auc", "delta_sens"):
            for nome, sinal in SINAIS.items():
                linha[f"{medida}_{nome}"] = g.loc[np.sign(g["delta_a"]) == sinal, medida].mean()
        linhas.append(linha)
    return linhas


def main(saida="resultados_melhorias"):
    out = Path(saida)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=len(MEDIAS_D_EVASAO)) as executor:
        tabela = pd.DataFrame([l for ls in executor.map(avaliar, MEDIAS_D_EVASAO) for l in ls])
    tabela.to_csv(out / "sensibilidade_desempenho.csv", index=False)
    print(tabela[tabela["formulacao"] == "F1"].iloc[:, :8].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--saida", default="resultados_melhorias")
    main(parser.parse_args().saida)
