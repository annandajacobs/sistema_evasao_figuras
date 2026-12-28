"""Métricas de discriminação e de concordância usadas nas análises."""
from __future__ import annotations

import numpy as np


def postos(valores) -> np.ndarray:
    """Postos a partir de 1, com média para empates."""
    _, inverso, contagem = np.unique(np.asarray(valores), return_inverse=True, return_counts=True)
    fim = np.cumsum(contagem)
    return (fim - (contagem - 1) / 2)[inverso]


def auc(y, escore) -> float:
    """AUC pela estatística de Mann-Whitney."""
    pos = np.asarray(y) == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    soma = postos(escore)[pos].sum()
    return float((soma - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def spearman(x, y) -> float:
    rx, ry = postos(x), postos(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def limiar_fpr(y, escore, fpr_max: float = 0.05) -> float:
    """Limiar de maior sensibilidade com FPR <= fpr_max (sinaliza escore >= limiar).

    Se vários limiares têm a mesma sensibilidade, fica o maior, de menor FPR.
    """
    y, escore = np.asarray(y), np.asarray(escore, dtype=float)
    cand = np.unique(escore)
    neg, pos = np.sort(escore[y == 0]), np.sort(escore[y == 1])
    fpr = 1 - np.searchsorted(neg, cand, side="left") / len(neg)
    sens = 1 - np.searchsorted(pos, cand, side="left") / len(pos)
    ok = np.flatnonzero(fpr <= fpr_max + 1e-12)
    if len(ok) == 0:
        return float("inf")
    melhor = ok[sens[ok] == sens[ok].max()]
    return float(cand[melhor[-1]])


def taxas(y, escore, limiar: float) -> tuple[float, float]:
    """Sensibilidade e taxa de falso positivo no limiar dado."""
    y = np.asarray(y)
    alarme = np.asarray(escore) >= limiar
    return float(alarme[y == 1].mean()), float(alarme[y == 0].mean())
