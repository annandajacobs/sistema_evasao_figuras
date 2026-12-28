"""Avaliações complementares no gerador mecanístico, com pesos fixos.

Corresponde às Seções 4.6 e 4.7 do artigo e à análise de grupos da Seção 3.8.

Saídas:
- comparação de F0, F0b, F1 e F2 a FPR fixo (5%) e nos 5% de maior escore;
- erro do sensor sobre a, c, ranking e sensibilidade, com e sem reconciliação;
- erro desigual entre dois grupos, com limiar por grupo e limiar único;
- suavização de c por pseudocontagens;
- intervalos empíricos entre sementes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from config import IRE_LIMIAR_BAIXO, IRE_LIMIAR_MEDIO, TOTAL_AULAS
from formulacoes import escore_fixo
from gerador_mecanistico import gerar_populacao_mecanistica
from ire import calcular_ire, frequencia_condicional, frequencia_condicional_contagens
from metricas import auc, spearman

SEEDS = [1, 7, 42, 123, 2024]
ERROS_SENSOR = [0.05, 0.10, 0.15, 0.20, 0.25]


def operating_point_at_fpr(y_true, scores, target_fpr=0.05):
    """Limiar definido na própria amostra, pelo quantil dos escores dos negativos."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    neg_scores = np.sort(s[y == 0])[::-1]
    if len(neg_scores) == 0:
        return {"fpr": np.nan, "sensibilidade": np.nan, "limiar": np.nan}
    k = max(1, int(np.ceil(target_fpr * len(neg_scores))))
    threshold = neg_scores[min(k - 1, len(neg_scores) - 1)]
    pred = s >= threshold
    fpr = float(pred[y == 0].mean())
    tpr = float(pred[y == 1].mean()) if np.any(y == 1) else np.nan
    return {"fpr": fpr, "sensibilidade": tpr, "limiar": float(threshold)}


def precisao_top_k(y_true, scores, k):
    """Proporção de evasões reais entre os k estudantes de maior escore."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    k = max(1, min(int(k), len(y)))
    idx = np.argsort(s, kind="stable")[-k:]
    return float(y[idx].mean())


def comparar_taxas_equivalentes(df: pd.DataFrame, fpr_alvo=0.05):
    y = df["evasao_real"].to_numpy()
    resultados = []
    for nome in ["F0", "F0b", "F1", "F2"]:
        escore = 100 * escore_fixo(nome, df["a"], df["f"], df["c"], df["d"])
        op = operating_point_at_fpr(y, escore, fpr_alvo)
        resultados.append({
            "indice": nome,
            "AUC": auc(y, escore),
            "FPR": op["fpr"],
            "sensibilidade_FPR_alvo": op["sensibilidade"],
            "limiar": op["limiar"],
            "top_5pct_precisao": precisao_top_k(y, escore, round(0.05 * len(df))),
        })
    return pd.DataFrame(resultados)


def avaliacao_multissemente(seeds=SEEDS, estruturas=("estado_compartilhado", "ruido_independente")):
    linhas = []
    for estrutura in estruturas:
        for seed in seeds:
            r = comparar_taxas_equivalentes(gerar_populacao_mecanistica(seed=seed, estrutura=estrutura))
            r["seed"] = seed
            r["estrutura"] = estrutura
            linhas.append(r)
    return pd.concat(linhas, ignore_index=True)


def simular_sensor(df, erro, seed):
    """Taxa de acesso registrada por um sensor com falsos positivos e negativos."""
    rng = np.random.default_rng(seed)
    verdadeiros = np.rint(df["a"].to_numpy() * TOTAL_AULAS).astype(int)
    falsos_negativos = rng.binomial(verdadeiros, erro)
    falsos_positivos = rng.binomial(TOTAL_AULAS - verdadeiros, erro)
    return (verdadeiros - falsos_negativos + falsos_positivos) / TOTAL_AULAS


def aplicar_erro_sensor(df, erro, seed, reconciliar=False):
    """Recalcula o IRE com o acesso medido pelo sensor.

    O sensor erra somente o acesso ao campus. A frequência em sala é observada
    de forma independente; ao recalcular c=f/a, o erro também afeta c. Quando
    a_sensor < f, c é truncado em 1. Com reconciliar=True, o acesso é antes
    corrigido para max(a_sensor, f), pois aula assistida implica presença.
    """
    f = df["f"].to_numpy()
    a_sensor = simular_sensor(df, erro, seed)
    inconsistentes = float(np.mean(a_sensor < f - 1e-12))
    if reconciliar:
        a_sensor = np.maximum(a_sensor, f)

    out = df.copy()
    out["a_sensor"] = a_sensor
    out["c_sensor"] = [frequencia_condicional(f0, a0) for f0, a0 in zip(f, a_sensor)]
    out["ire_sensor"] = [calcular_ire(a0, c0, d0) for a0, c0, d0 in zip(out["a_sensor"], out["c_sensor"], out["d"])]
    op = operating_point_at_fpr(out["evasao_real"], out["ire_sensor"], 0.05)
    return out, {
        "erro_sensor": erro,
        "reconciliado": reconciliar,
        "erro_abs_a": float(np.mean(np.abs(out["a_sensor"] - out["a"]))),
        "erro_abs_c": float(np.mean(np.abs(out["c_sensor"] - out["c"]))),
        "spearman_ire": spearman(out["ire"], out["ire_sensor"]),
        "prop_a_menor_que_f": inconsistentes,
        "fpr_5pct": op["fpr"],
        "sensibilidade_5pct": op["sensibilidade"],
    }


def avaliar_erro_sensor(seeds=SEEDS):
    linhas = []
    for seed in seeds:
        df = gerar_populacao_mecanistica(seed=seed)
        for erro in ERROS_SENSOR:
            for reconciliar in (False, True):
                _, r = aplicar_erro_sensor(df, erro, seed + 10000, reconciliar)
                r["seed"] = seed
                linhas.append(r)
    return pd.DataFrame(linhas).sort_values(["reconciliado", "erro_sensor", "seed"], ignore_index=True)


def avaliar_bias_grupos(seeds=SEEDS):
    """Dois grupos sorteados ao acaso, com erro de sensor de 5% e 20%.

    Compara o limiar calibrado em cada grupo com um limiar único, calibrado na
    amostra inteira.
    """
    linhas = []
    for seed in seeds:
        df = gerar_populacao_mecanistica(seed=seed)
        rng = np.random.default_rng(seed + 5000)
        grupos = rng.choice(["G1", "G2"], size=len(df))
        configuracao = [("G1", 0.05, seed + 1), ("G2", 0.20, seed + 2)]
        subs = {g: aplicar_erro_sensor(df.loc[grupos == g], erro, s)[0] for g, erro, s in configuracao}
        todos = pd.concat(subs.values())
        limiar_unico = operating_point_at_fpr(todos["evasao_real"], todos["ire_sensor"], 0.05)["limiar"]

        for grupo, erro, _ in configuracao:
            y = subs[grupo]["evasao_real"].to_numpy()
            escore = subs[grupo]["ire_sensor"].to_numpy()
            limiar_grupo = operating_point_at_fpr(y, escore, 0.05)["limiar"]
            for tipo, limiar in [("por_grupo", limiar_grupo), ("unico", limiar_unico)]:
                alarme = escore >= limiar
                linhas.append({
                    "seed": seed,
                    "grupo": grupo,
                    "erro_sensor": erro,
                    "tipo_limiar": tipo,
                    "taxa_sinalizacao": float(alarme.mean()),
                    "sensibilidade": float(alarme[y == 1].mean()),
                    "fpr": float(alarme[y == 0].mean()),
                })
    return pd.DataFrame(linhas)


def avaliar_suavizacao(seed=42):
    df = gerar_populacao_mecanistica(seed=seed)
    # Reconstrói contagens a partir de uma janela de 80 dias.
    dias_campus = np.maximum(np.rint(df["a"] * TOTAL_AULAS).astype(int), 0)
    presencas_aula = np.minimum(np.rint(df["f"] * TOTAL_AULAS).astype(int), dias_campus)
    alpha, beta = 1.0, 1.0
    df["c_suavizado"] = [
        frequencia_condicional_contagens(int(f), int(a), alpha, beta)
        for f, a in zip(presencas_aula, dias_campus)
    ]
    df["ire_suavizado"] = [calcular_ire(a, c, d) for a, c, d in zip(df["a"], df["c_suavizado"], df["d"])]
    return df[["id_estudante", "a", "c", "c_suavizado", "ire", "ire_suavizado", "evasao_real"]]


def resumir_suavizacao(df):
    def cruzaram(limiar):
        return int(((df["ire"] <= limiar) & (df["ire_suavizado"] > limiar)).sum())

    return pd.DataFrame([{
        "c_medio": df["c"].mean(),
        "c_suavizado_medio": df["c_suavizado"].mean(),
        "ire_medio": df["ire"].mean(),
        "ire_suavizado_medio": df["ire_suavizado"].mean(),
        "dif_abs_media_ire": (df["ire_suavizado"] - df["ire"]).abs().mean(),
        "cruzaram_limiar_33": cruzaram(IRE_LIMIAR_BAIXO),
        "cruzaram_limiar_66": cruzaram(IRE_LIMIAR_MEDIO),
    }])


def resumir_intervalos(df, grupo_cols, valor_col):
    return (
        df.groupby(grupo_cols)[valor_col]
        .agg(media="mean", minimo="min", maximo="max", dp="std")
        .reset_index()
    )


def main(saida="resultados_melhorias"):
    out = Path(saida)
    out.mkdir(parents=True, exist_ok=True)

    taxas = avaliacao_multissemente()
    taxas.to_csv(out / "taxas_equivalentes.csv", index=False)
    resumir_intervalos(taxas, ["estrutura", "indice"], "sensibilidade_FPR_alvo").to_csv(out / "taxas_equivalentes_intervalos.csv", index=False)

    sensor = avaliar_erro_sensor()
    sensor.to_csv(out / "erro_sensor.csv", index=False)
    resumir_intervalos(sensor, ["reconciliado", "erro_sensor"], "sensibilidade_5pct").to_csv(out / "erro_sensor_intervalos.csv", index=False)

    avaliar_bias_grupos().to_csv(out / "bias_grupos.csv", index=False)

    suav = avaliar_suavizacao()
    suav.to_csv(out / "suavizacao_pseudocontagens.csv", index=False)
    resumir_suavizacao(suav).to_csv(out / "suavizacao_resumo.csv", index=False)

    print(f"Resultados gravados em: {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--saida", default="resultados_melhorias")
    args = parser.parse_args()
    main(args.saida)
