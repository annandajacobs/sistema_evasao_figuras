"""Erro de sensor na grade de condições: o ganho do acesso resiste? (Seção 4.7).

Repete a grade completa com o acesso medido por um sensor que erra com a mesma
probabilidade em dias de presença e de ausência. O erro atinge treino, validação
e teste, e os pesos ajustados são estimados com o acesso já medido com erro. A
referência F0 não usa o acesso e, portanto, não é afetada.

Saída (em --saida): erro_sensor_grade.csv, com uma linha por taxa de erro,
reconciliação, tipo de pesos e formulação. As colunas neg, zero e pos agrupam os
efeitos pelo sinal de delta_a. Com erro zero, os valores são os da grade principal.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from analises.avaliacao_melhorias import simular_sensor
from analises.mapa_condicoes import (
    C_EVASAO, DELTAS_A, FPR_MAX, SEMENTES, dividir_estratificado, resumir_celulas,
)
from formulacoes import ajustar_logistica, escore_fixo, variaveis
from gerador_grade import ESTRUTURAS, gerar_populacao_grade
from metricas import auc, limiar_fpr, taxas

ERROS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
FORMULACOES = ("F1", "F2")
DESLOCAMENTO_SEMENTE = 10000
SINAIS = {"neg": -1, "zero": 0, "pos": 1}
PROCESSOS = 4


def medir_acesso(df, erro, seed, reconciliar):
    """Acesso registrado e frequência condicional, truncada em 1 se a_sensor < f."""
    f = df["f"].to_numpy()
    a = simular_sensor(df, erro, seed + DESLOCAMENTO_SEMENTE)
    if reconciliar:
        a = np.maximum(a, f)
    c = np.divide(f, a, out=np.ones(len(f)), where=a > 0)
    return a, np.minimum(c, 1.0)


def avaliar_replica(seed, delta_a, c_evasao, estrutura):
    rng = np.random.default_rng(seed)
    df = gerar_populacao_grade(rng, delta_a, c_evasao, estrutura)
    y, f, d = (df[v].to_numpy() for v in ("y", "f", "d"))
    treino, valid, teste = dividir_estratificado(y, rng)

    def medir(formulacao, pesos, a, c):
        if pesos == "fixos":
            s = escore_fixo(formulacao, a, f, c, d)
        else:
            X = variaveis(formulacao, a, f, c, d)
            s = X @ ajustar_logistica(X[treino], y[treino])[1:]
        sens, _ = taxas(y[teste], s[teste], limiar_fpr(y[valid], s[valid], FPR_MAX))
        return auc(y[teste], s[teste]), sens

    a0, c0 = df["a"].to_numpy(), df["c"].to_numpy()
    referencia = {pesos: medir("F0", pesos, a0, c0) for pesos in ("ajustados", "fixos")}

    linhas = []
    for erro, reconciliar in product(ERROS, (False, True)):
        a, c = medir_acesso(df, erro, seed, reconciliar)
        for pesos, formulacao in product(referencia, FORMULACOES):
            valor_auc, sens = medir(formulacao, pesos, a, c)
            auc_ref, sens_ref = referencia[pesos]
            linhas.append({
                "erro_sensor": erro, "reconciliado": reconciliar, "referencia": "F0",
                "pesos": pesos, "formulacao": formulacao, "estrutura": estrutura,
                "delta_a": delta_a, "c_evasao": c_evasao, "seed": seed,
                "auc": valor_auc, "auc_ref": auc_ref,
                "delta_auc": valor_auc - auc_ref, "delta_sens": sens - sens_ref,
            })
    return linhas


def avaliar_bloco(bloco):
    estrutura, delta_a = bloco
    return [l for c in C_EVASAO for seed in SEMENTES
            for l in avaliar_replica(seed, delta_a, c, estrutura)]


def resumir(replicas):
    linhas = []
    for (erro, reconciliado), r in replicas.groupby(["erro_sensor", "reconciliado"]):
        for (pesos, formulacao), g in resumir_celulas(r).groupby(["pesos", "formulacao"]):
            ganho = g["regime"] == "ganho"
            linha = {
                "erro_sensor": erro, "reconciliado": reconciliado,
                "pesos": pesos, "formulacao": formulacao,
                "ganho": int(ganho.sum()), "neutro": int((g["regime"] == "neutro").sum()),
                "perda": int((g["regime"] == "perda").sum()),
                "ganhos_delta_a_nao_negativo": int((ganho & (g["delta_a"] >= 0)).sum()),
                "delta_auc_min": g["delta_auc"].min(), "delta_auc_max": g["delta_auc"].max(),
            }
            for medida in ("delta_auc", "delta_sens"):
                for nome, sinal in SINAIS.items():
                    linha[f"{medida}_{nome}"] = g.loc[np.sign(g["delta_a"]) == sinal, medida].mean()
            linhas.append(linha)
    return pd.DataFrame(linhas)


def main(saida="resultados_melhorias"):
    out = Path(saida)
    out.mkdir(parents=True, exist_ok=True)
    blocos = list(product(ESTRUTURAS, DELTAS_A))
    with ProcessPoolExecutor(max_workers=PROCESSOS) as executor:
        replicas = pd.DataFrame([l for ls in executor.map(avaliar_bloco, blocos) for l in ls])
    tabela = resumir(replicas)
    tabela.to_csv(out / "erro_sensor_grade.csv", index=False)
    print(tabela[tabela["formulacao"] == "F1"].drop(columns="formulacao").round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--saida", default="resultados_melhorias")
    main(parser.parse_args().saida)
