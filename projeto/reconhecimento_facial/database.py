"""
Armazenamento local dos encodings faciais cadastrados
"""

import os
import pickle
from datetime import date

CAMINHO_BANCO = os.path.join(os.path.dirname(__file__), "encodings_faciais.pkl")


def _carregar_banco() -> dict:
    if not os.path.exists(CAMINHO_BANCO):
        return {"encodings": {}, "registros_presenca": []}
    with open(CAMINHO_BANCO, "rb") as f:
        return pickle.load(f)


def _salvar_banco(banco: dict) -> None:
    with open(CAMINHO_BANCO, "wb") as f:
        pickle.dump(banco, f)


def salvar_encoding(id_estudante: int, encoding) -> None:
    """Adiciona um novo encoding facial ao cadastro do estudante."""
    banco = _carregar_banco()
    banco["encodings"].setdefault(id_estudante, [])
    banco["encodings"][id_estudante].append(encoding)
    _salvar_banco(banco)


def carregar_encodings() -> dict:
    """Retorna {id_estudante: [encodings]} para todos os estudantes cadastrados."""
    return _carregar_banco()["encodings"]


def estudante_ja_registrado_hoje(id_estudante: int, data: date = None) -> bool:
    """
    Evita múltiplos registros de presença do mesmo estudante no mesmo dia
    (ex.: aluno passa várias vezes na frente da câmera).
    """
    data = data or date.today()
    banco = _carregar_banco()
    return any(
        r["id_estudante"] == id_estudante and r["data"] == data
        for r in banco["registros_presenca"]
    )


def registrar_presenca(id_estudante: int, data: date = None) -> bool:
    """
    Registra a presença física do estudante no campus para o dia informado.
    Retorna False se já havia registro nesse dia (idempotente).
    """
    data = data or date.today()
    if estudante_ja_registrado_hoje(id_estudante, data):
        return False

    banco = _carregar_banco()
    banco["registros_presenca"].append({
        "id_estudante": id_estudante,
        "data": data,
        "situacao": "PRESENTE",
    })
    _salvar_banco(banco)
    return True


def exportar_presenca_campus(caminho_csv: str) -> None:
    """Exporta os registros de presença do banco local para CSV (compatível
    com presenca_campus.csv usado no restante do pipeline)."""
    import pandas as pd
    banco = _carregar_banco()
    pd.DataFrame(banco["registros_presenca"]).to_csv(caminho_csv, index=False)
