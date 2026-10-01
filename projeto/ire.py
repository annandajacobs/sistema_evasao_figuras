from __future__ import annotations

import numpy as np

from config import PESO_ACESSO, PESO_FREQUENCIA, PESO_DESEMPENHO
from config import IRE_LIMIAR_BAIXO, IRE_LIMIAR_MEDIO


def frequencia_condicional(taxa_frequencia: float, taxa_acesso: float) -> float:
    """Calcula c=f/a

    Quando a=0, adota c=1, pois não há presença no campus em que uma falta
    em sala possa ser atribuída ao estudante
    """
    if not 0 <= taxa_frequencia <= 1:
        raise ValueError("taxa_frequencia deve estar em [0, 1]")
    if not 0 <= taxa_acesso <= 1:
        raise ValueError("taxa_acesso deve estar em [0, 1]")
    if taxa_acesso == 0:
        return 1.0
    return float(np.clip(taxa_frequencia / taxa_acesso, 0, 1))


def frequencia_condicional_contagens(presencas_aula: int, dias_no_campus: int, alpha: float = 0.0, beta: float = 0.0) -> float:
    """Calcula c a partir das contagens F/A, com pseudo-contagens opcionais"""
    if presencas_aula < 0 or dias_no_campus < 0 or presencas_aula > dias_no_campus:
        raise ValueError("É necessário 0 <= presencas_aula <= dias_no_campus")
    if alpha < 0 or beta < 0:
        raise ValueError("alpha e beta devem ser não negativos")
    if dias_no_campus == 0 and alpha == 0 and beta == 0:
        return 1.0
    return float(np.clip((presencas_aula + alpha) / (dias_no_campus + alpha + beta), 0, 1))


def calcular_ire(
    taxa_acesso: float,
    taxa_frequencia_condicional: float,
    desempenho: float,
    *,
    peso_acesso: float = PESO_ACESSO,
    peso_frequencia: float = PESO_FREQUENCIA,
    peso_desempenho: float = PESO_DESEMPENHO,
) -> float:
    """Equação IRE = 100*[wa(1-a)+wc(1-c)+wd(1-d)]"""
    valores = [
        ("taxa_acesso", taxa_acesso),
        ("taxa_frequencia_condicional", taxa_frequencia_condicional),
        ("desempenho", desempenho),
    ]
    for nome, valor in valores:
        if not 0 <= valor <= 1:
            raise ValueError(f"{nome}={valor} fora do intervalo [0, 1]")

    pesos = np.array([peso_acesso, peso_frequencia, peso_desempenho], dtype=float)
    if np.any(pesos < 0) or not np.isclose(pesos.sum(), 1.0):
        raise ValueError("Os pesos devem ser não negativos e somar 1")

    ire = 100 * (
        peso_acesso * (1 - taxa_acesso)
        + peso_frequencia * (1 - taxa_frequencia_condicional)
        + peso_desempenho * (1 - desempenho)
    )
    return round(float(ire), 2)


def calcular_ire_agregado(
    taxa_acesso: float,
    taxa_frequencia: float,
    desempenho: float,
    *,
    peso_acesso: float = PESO_ACESSO,
    peso_frequencia: float = PESO_FREQUENCIA,
    peso_desempenho: float = PESO_DESEMPENHO,
) -> float:
    """Formulação inicial, mantida apenas como referência"""
    return calcular_ire(
        taxa_acesso,
        taxa_frequencia,
        desempenho,
        peso_acesso=peso_acesso,
        peso_frequencia=peso_frequencia,
        peso_desempenho=peso_desempenho,
    )


def classificar_risco(ire: float) -> str:
    if ire <= IRE_LIMIAR_BAIXO:
        return "BAIXO"
    if ire <= IRE_LIMIAR_MEDIO:
        return "MEDIO"
    return "ALTO"
