"""Escores de risco comparados no artigo (Tabela 1), com pesos fixos ou ajustados.

F0   wf(1-f) + wd(1-d)              referência sem acesso
F1   wa(1-a) + wc(1-c) + wd(1-d)    IRE, frequência condicional c=f/a
F2   wa(1-a) + wf(1-f) + wd(1-d)    frequência agregada
F3   w1(1-a) + w2(a-f) + wd(1-d)    decomposição aditiva da ausência
F0b  0,5(1-c) + 0,5(1-d)            usa acesso indiretamente, por c=f/a

Os escores ficam na escala [0, 1]; o IRE de 0 a 100 corresponde a 100*F1.
"""
from __future__ import annotations

import numpy as np

from config import PESO_ACESSO, PESO_DESEMPENHO, PESO_FREQUENCIA

_PESOS_REFERENCIA = (PESO_ACESSO, PESO_FREQUENCIA, PESO_DESEMPENHO)

PESOS_FIXOS = {
    "F0": (0.5, 0.5),
    "F1": _PESOS_REFERENCIA,
    "F2": _PESOS_REFERENCIA,
    "F3": _PESOS_REFERENCIA,
    "F0b": (0.5, 0.5),
}

RIDGE = 1e-4


def variaveis(formulacao: str, a, f, c, d) -> np.ndarray:
    """Matriz (n, k) com as parcelas de risco da formulação, sem pesos."""
    a, f, c, d = (np.asarray(v, dtype=float) for v in (a, f, c, d))
    parcelas = {
        "F0": (1 - f, 1 - d),
        "F1": (1 - a, 1 - c, 1 - d),
        "F2": (1 - a, 1 - f, 1 - d),
        "F3": (1 - a, a - f, 1 - d),
        "F0b": (1 - c, 1 - d),
    }
    if formulacao not in parcelas:
        raise ValueError(f"formulação desconhecida: {formulacao}")
    return np.column_stack(parcelas[formulacao])


def escore_fixo(formulacao: str, a, f, c, d) -> np.ndarray:
    return variaveis(formulacao, a, f, c, d) @ np.array(PESOS_FIXOS[formulacao])


def ajustar_logistica(X, y, ridge: float = RIDGE, max_iter: int = 100, tol: float = 1e-8):
    """Regressão logística por Newton-Raphson com penalização ridge.

    Minimiza a log-verossimilhança negativa somada mais (ridge/2)*||beta||^2.
    O intercepto não é penalizado e os coeficientes têm sinal livre.
    Retorna o vetor [intercepto, coeficientes...].
    """
    X = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
    y = np.asarray(y, dtype=float)
    penal = np.full(X.shape[1], ridge)
    penal[0] = 0.0

    def objetivo(b):
        eta = X @ b
        return np.logaddexp(0, eta).sum() - y @ eta + 0.5 * penal @ (b * b)

    beta = np.zeros(X.shape[1])
    atual = objetivo(beta)
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -500, 500)))
        grad = X.T @ (p - y) + penal * beta
        hess = (X * (p * (1 - p))[:, None]).T @ X + np.diag(penal)
        hess[0, 0] += 1e-12
        passo = np.linalg.solve(hess, grad)
        # Reduz o passo quando ele piora o objetivo (casos quase separáveis).
        t = 1.0
        while t > 1e-6 and objetivo(beta - t * passo) > atual + 1e-12:
            t /= 2
        beta = beta - t * passo
        atual = objetivo(beta)
        if np.max(np.abs(t * passo)) < tol:
            break
    return beta
