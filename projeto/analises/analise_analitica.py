"""Bloco analítico da revisão do IRE."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def decomposicao_ausencia(a: float, c: float) -> dict:
    """Verifica 1-f = (1-a) + a(1-c), com f=a*c."""
    f = a * c
    esquerda = 1 - f
    direita = (1 - a) + a * (1 - c)
    return {
        "a": a,
        "c": c,
        "f": f,
        "1-f": esquerda,
        "(1-a)+a(1-c)": direita,
        "erro_identidade": abs(esquerda - direita),
    }


def termos_ire(a: float, c: float, d: float, wa=0.30, wc=0.35, wd=0.35):
    """Retorna os termos da Equação 2 e suas derivadas parciais."""
    ire = 100 * (wa * (1-a) + wc * (1-c) + wd * (1-d))
    return {
        "ire": ire,
        "dIRE_da": -100 * wa,
        "dIRE_dc": -100 * wc,
        "dIRE_dd": -100 * wd,
    }


def variancia_binomial_condicional(a: float, c: float, n_dias: int) -> float:
    """Aproximação Var(c_hat | A=n_dias*a) para presença condicional.

    Quando o número esperado de dias no campus cai, a variância aumenta.
    """
    n_campus = max(n_dias * a, 1e-12)
    return c * (1-c) / n_campus


def tabela_analitica():
    linhas = []
    for a in [0.01, 0.05, 0.10, 0.30, 0.50, 0.80]:
        linhas.append({
            "a": a,
            "var_c_se_c_0.5_n80": variancia_binomial_condicional(a, 0.5, 80),
            "desvio_c": np.sqrt(variancia_binomial_condicional(a, 0.5, 80)),
        })
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--saida", type=Path, default=Path("resultados_melhorias"))
    saida = parser.parse_args().saida
    saida.mkdir(parents=True, exist_ok=True)
    tabela_analitica().to_csv(saida / "variancia_condicional.csv", index=False)

    print("Identidade 1-f = (1-a) + a(1-c)")
    print(pd.DataFrame([
        decomposicao_ausencia(0.2, 0.4),
        decomposicao_ausencia(0.8, 0.4),
    ]).to_string(index=False))
    print("\nDerivadas do IRE (pesos de referência):")
    print(termos_ire(0.8, 0.6, 0.7))
    print("\nVariância aproximada de c quando a diminui:")
    print(tabela_analitica().to_string(index=False))
