"""Gerador mecanístico para quebrar a circularidade do cenário de evasão parcial.

O desfecho real de evasão é gerado a partir de um estado latente. As variáveis
observadas (acesso, frequência e desempenho) são apenas medições ruidosas desse
estado. Assim, o rótulo de evasão não é definido pelas mesmas variáveis que
compõem o IRE.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from config import TOTAL_ESTUDANTES, TOTAL_AULAS
from ire import calcular_ire, calcular_ire_agregado, frequencia_condicional

Estado = Literal["REGULAR", "BARREIRA_LOGISTICA", "DESENGAJADO"]


@dataclass(frozen=True)
class ParametrosEstado:
    prob_estado: float
    media_acesso: float
    desvio_acesso: float
    media_condicional: float
    desvio_condicional: float
    media_desempenho: float
    desvio_desempenho: float
    prob_evasao: float


ESTADOS = {
    "REGULAR": ParametrosEstado(0.70, 0.86, 0.07, 0.88, 0.07, 0.75, 0.08, 0.03),
    "BARREIRA_LOGISTICA": ParametrosEstado(0.20, 0.48, 0.12, 0.86, 0.08, 0.73, 0.09, 0.10),
    "DESENGAJADO": ParametrosEstado(0.10, 0.87, 0.08, 0.46, 0.11, 0.68, 0.09, 0.45),
}


def _normal_truncada(rng, media, desvio, n, lo=0.0, hi=1.0):
    return np.clip(rng.normal(media, desvio, n), lo, hi)


def _sortear_estados(rng, n):
    nomes = list(ESTADOS)
    probs = [ESTADOS[nome].prob_estado for nome in nomes]
    return rng.choice(nomes, size=n, p=probs)


def gerar_populacao_mecanistica(
    seed: int = 42,
    n: int = TOTAL_ESTUDANTES,
    estrutura: str = "estado_compartilhado",
) -> pd.DataFrame:
    """Gera estudantes com desfecho de evasão independente das fórmulas do IRE.

    estrutura='estado_compartilhado' mantém correlação moderada entre c e d por
    meio do estado latente. estrutura='ruido_independente' adiciona um segundo
    mecanismo de correlação, com ruídos independentes e maior heterogeneidade.
    """
    rng = np.random.default_rng(seed)
    estados = _sortear_estados(rng, n)

    a = np.zeros(n)
    c = np.zeros(n)
    d = np.zeros(n)
    evasao = np.zeros(n, dtype=int)

    for estado, par in ESTADOS.items():
        idx = np.where(estados == estado)[0]
        m = len(idx)
        if m == 0:
            continue

        if estrutura == "estado_compartilhado":
            fator = rng.normal(0, 1, m)
            a[idx] = np.clip(par.media_acesso + par.desvio_acesso * fator + rng.normal(0, par.desvio_acesso * 0.35, m), 0.01, 1)
            c[idx] = np.clip(par.media_condicional + par.desvio_condicional * fator + rng.normal(0, par.desvio_condicional * 0.45, m), 0.0, 1)
            d[idx] = np.clip(par.media_desempenho + par.desvio_desempenho * fator + rng.normal(0, par.desvio_desempenho * 0.50, m), 0.0, 1)
        elif estrutura == "ruido_independente":
            a[idx] = _normal_truncada(rng, par.media_acesso, par.desvio_acesso * 1.25, m, 0.01, 1)
            c[idx] = _normal_truncada(rng, par.media_condicional, par.desvio_condicional * 1.25, m)
            d[idx] = _normal_truncada(rng, par.media_desempenho, par.desvio_desempenho * 1.25, m)
        else:
            raise ValueError("estrutura deve ser 'estado_compartilhado' ou 'ruido_independente'")

        evasao[idx] = rng.binomial(1, par.prob_evasao, m)

    # Registros granulares vetorizados: 80 dias por estudante.
    campus = rng.random((n, TOTAL_AULAS)) < a[:, None]
    aulas = campus & (rng.random((n, TOTAL_AULAS)) < c[:, None])
    a_obs = campus.mean(axis=1)
    f_obs = aulas.mean(axis=1)

    df = pd.DataFrame({
        "id_estudante": np.arange(1, n + 1),
        "estado_latente": estados,
        "evasao_real": evasao,
        "a_verdadeiro": a,
        "c_verdadeiro": c,
        "d_verdadeiro": d,
        "a": a_obs,
        "f": f_obs,
        "d": d,
    })
    df["c"] = [frequencia_condicional(f, aa) for f, aa in zip(df["f"], df["a"])]
    df["ire"] = 100 * (0.30 * (1 - df["a"]) + 0.35 * (1 - df["c"]) + 0.35 * (1 - df["d"]))
    df["ire_agregado"] = 100 * (0.30 * (1 - df["a"]) + 0.35 * (1 - df["f"]) + 0.35 * (1 - df["d"]))
    return df
