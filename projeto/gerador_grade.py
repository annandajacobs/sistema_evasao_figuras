"""Gerador da grade de condições (Seção 3.5 do artigo).

O desfecho y é sorteado antes das medidas. A grade varia a diferença de acesso
médio entre o grupo de evasão e os demais (delta_a) e a frequência condicional
média do grupo de evasão (c_evasao).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import TOTAL_AULAS, TOTAL_ESTUDANTES

ESTRUTURAS = ("ruido_independente", "fator_compartilhado")

PREVALENCIA = 0.08
ACESSO_MEDIO = 0.80
C_DEMAIS = 0.85
D_EVASAO = 0.70
D_DEMAIS = 0.72
DESVIO_RUIDO = 0.10
CARGA_FATOR = 0.6


def gerar_populacao_grade(
    rng: np.random.Generator,
    delta_a: float,
    c_evasao: float,
    estrutura: str = "ruido_independente",
    prevalencia: float = PREVALENCIA,
    n: int = TOTAL_ESTUDANTES,
    d_evasao: float = D_EVASAO,
) -> pd.DataFrame:
    """Gera uma réplica com as colunas y, a, f, c e d."""
    if estrutura not in ESTRUTURAS:
        raise ValueError(f"estrutura deve ser uma de {ESTRUTURAS}")

    y = (rng.random(n) < prevalencia).astype(int)

    if estrutura == "fator_compartilhado":
        z = rng.normal(0, 1, n)

        def ruido():
            return DESVIO_RUIDO * (
                CARGA_FATOR * z + np.sqrt(1 - CARGA_FATOR**2) * rng.normal(0, 1, n)
            )
    else:
        def ruido():
            return rng.normal(0, DESVIO_RUIDO, n)

    a = np.clip(ACESSO_MEDIO + delta_a * y + ruido(), 0.05, 1.0)
    c = np.clip(np.where(y == 1, c_evasao, C_DEMAIS) + ruido(), 0.0, 1.0)
    d = np.clip(np.where(y == 1, d_evasao, D_DEMAIS) + ruido(), 0.0, 1.0)

    # Registros diários; a, f e c são recalculados a partir deles.
    campus = rng.random((n, TOTAL_AULAS)) < a[:, None]
    aula = campus & (rng.random((n, TOTAL_AULAS)) < c[:, None])
    a_obs = campus.mean(axis=1)
    f_obs = aula.mean(axis=1)
    c_obs = np.divide(f_obs, a_obs, out=np.ones(n), where=a_obs > 0)

    return pd.DataFrame({"y": y, "a": a_obs, "f": f_obs, "c": c_obs, "d": d})
