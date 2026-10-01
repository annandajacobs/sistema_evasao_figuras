"""Avaliações adicionais.

Saídas:
- comparação a falso-alarm rate fixo (5%) e top-k;
- mapa de calor de prevalência x c médio;
- erro do sensor sobre a, c, ranking e taxa de alarme;
- erro desigual entre dois grupos;
- comparação com suavização de c por pseudo-contagens;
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

from gerador_mecanistico import gerar_populacao_mecanistica
from ire import calcular_ire, calcular_ire_agregado, frequencia_condicional, frequencia_condicional_contagens

SEEDS = [1, 7, 42, 123, 2024]


def auc_rank(y_true, scores):
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = y == 1
    neg = y == 0
    n_pos, n_neg = pos.sum(), neg.sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    # Mann-Whitney com média para empates.
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2
        i = j
    sum_pos = ranks[pos].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def operating_point_at_fpr(y_true, scores, target_fpr=0.05):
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


def top_k_sensibilidade(y_true, scores, k):
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    k = max(1, min(int(k), len(y)))
    idx = np.argsort(s)[-k:]
    return float(y[idx].mean())


def _rankdata(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_values[j] == sorted_values[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2
        i = j
    return ranks


def spearman(a, b):
    ra, rb = _rankdata(a), _rankdata(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def comparar_taxas_equivalentes(df: pd.DataFrame, fpr_alvo=0.05):
    y = df["evasao_real"].to_numpy()
    resultados = []
    for nome, col in [
        ("IRE", "ire"),
        ("IRE_sem_acesso", "ire_sem_acesso"),
        ("IRE_agregado", "ire_agregado"),
    ]:
        op = operating_point_at_fpr(y, df[col], fpr_alvo)
        resultados.append({
            "indice": nome,
            "AUC": auc_rank(y, df[col]),
            "FPR": op["fpr"],
            "sensibilidade_FPR_alvo": op["sensibilidade"],
            "limiar": op["limiar"],
            "top_5pct_sensibilidade": top_k_sensibilidade(y, df[col], round(0.05 * len(df))),
        })
    return pd.DataFrame(resultados)


def adicionar_indices(df):
    out = df.copy()
    out["ire_sem_acesso"] = [
        calcular_ire(a, c, d, peso_acesso=0.0, peso_frequencia=0.5, peso_desempenho=0.5)
        for a, c, d in zip(out["a"], out["c"], out["d"])
    ]
    out["ire_agregado"] = [
        calcular_ire_agregado(a, f, d)
        for a, f, d in zip(out["a"], out["f"], out["d"])
    ]
    return out


def avaliacao_multissemente(seeds=SEEDS, estruturas=("estado_compartilhado", "ruido_independente")):
    linhas = []
    for estrutura in estruturas:
        for seed in seeds:
            df = adicionar_indices(gerar_populacao_mecanistica(seed=seed, estrutura=estrutura))
            r = comparar_taxas_equivalentes(df)
            r["seed"] = seed
            r["estrutura"] = estrutura
            linhas.append(r)
    return pd.concat(linhas, ignore_index=True)




def experimento_evasao_parcial(seed=42, n=5000):
    """Reproduz o cenário central.

    8% dos estudantes recebem a configuração EP: a~N(.88,.06),
    c~N(.45,.10), d~N(.68,.08). Os demais usam a população-base
    mecanística como referência de comportamento normal. A análise é feita
    no estrato 0.63 <= d <= 0.73.
    """
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.08).astype(int)

    # Grupo de referência: medidas normais com desempenho semelhante ao EP.
    a = np.where(y == 1, rng.normal(0.88, 0.06, n), rng.normal(0.86, 0.07, n))
    c = np.where(y == 1, rng.normal(0.45, 0.10, n), rng.normal(0.88, 0.07, n))
    d = np.where(y == 1, rng.normal(0.68, 0.08, n), rng.normal(0.75, 0.08, n))
    a = np.clip(a, 0.01, 1.0)
    c = np.clip(c, 0.0, 1.0)
    d = np.clip(d, 0.0, 1.0)

    campus = rng.random((n, 80)) < a[:, None]
    aulas = campus & (rng.random((n, 80)) < c[:, None])
    a_obs = campus.mean(axis=1)
    f_obs = aulas.mean(axis=1)
    c_obs = np.divide(f_obs, a_obs, out=np.ones(n), where=a_obs > 0)

    ire = 100 * (0.30 * (1 - a_obs) + 0.35 * (1 - c_obs) + 0.35 * (1 - d))
    ire_sem = 100 * (0.50 * (1 - f_obs) + 0.50 * (1 - d))
    ire_f = 100 * (0.30 * (1 - a_obs) + 0.35 * (1 - f_obs) + 0.35 * (1 - d))
    apenas_d = 1 - d

    estrato = (d >= 0.63) & (d <= 0.73)
    y_e = y[estrato]
    scores = {
        "Apenas desempenho": apenas_d[estrato],
        "IRE sem acesso": ire_sem[estrato],
        "IREf": ire_f[estrato],
        "IRE": ire[estrato],
    }
    linhas = []
    for nome, score in scores.items():
        linhas.append({
            "seed": seed,
            "pontuacao": nome,
            "n_evasao_parcial": int(y_e.sum()),
            "n_demais": int((y_e == 0).sum()),
            "AUC": auc_rank(y_e, score),
            "EP_acima_33": float((score[y_e == 1] > 33).mean()) if np.any(y_e == 1) else np.nan,
            "demais_acima_33": float((score[y_e == 0] > 33).mean()) if np.any(y_e == 0) else np.nan,
        })
    return pd.DataFrame(linhas)


def avaliar_evasao_parcial(seeds=SEEDS):
    return pd.concat([experimento_evasao_parcial(seed) for seed in seeds], ignore_index=True)


def aplicar_erro_sensor(df, erro, seed):
    """Aplica falsos positivos e falsos negativos ao acesso observado.

    O sensor mede somente acesso ao campus. A frequência de sala permanece
    observada independentemente; ao recomputar c=f/a, o erro do sensor passa
    a afetar também a frequência condicional.
    """
    rng = np.random.default_rng(seed)
    a = df["a"].to_numpy().copy()
    total_dias = 80
    verdadeiros = np.rint(a * total_dias).astype(int)
    falsos_negativos = rng.binomial(verdadeiros, erro)
    falsos_positivos = rng.binomial(total_dias - verdadeiros, erro)
    observados = verdadeiros - falsos_negativos + falsos_positivos
    a_sensor = observados / total_dias

    out = df.copy()
    out["a_sensor"] = a_sensor
    out["c_sensor"] = [frequencia_condicional(f, a0) for f, a0 in zip(out["f"], out["a_sensor"])]
    out["ire_sensor"] = [calcular_ire(a0, c0, d0) for a0, c0, d0 in zip(out["a_sensor"], out["c_sensor"], out["d"])]
    op = operating_point_at_fpr(out["evasao_real"], out["ire_sensor"], 0.05)
    return out, {
        "erro_sensor": erro,
        "erro_abs_a": float(np.mean(np.abs(out["a_sensor"] - out["a"]))),
        "erro_abs_c": float(np.mean(np.abs(out["c_sensor"] - out["c"]))),
        "spearman_ire": spearman(out["ire"].to_numpy(), out["ire_sensor"].to_numpy()),
        "fpr_5pct": op["fpr"],
        "sensibilidade_5pct": op["sensibilidade"],
    }


def avaliar_erro_sensor(seeds=SEEDS):
    linhas = []
    for erro in [0.05, 0.10, 0.15, 0.20, 0.25]:
        for seed in seeds:
            df = adicionar_indices(gerar_populacao_mecanistica(seed=seed))
            _, r = aplicar_erro_sensor(df, erro, seed + 10000)
            r["seed"] = seed
            linhas.append(r)
    return pd.DataFrame(linhas)


def avaliar_bias_grupos(seeds=SEEDS):
    linhas = []
    for seed in seeds:
        df = adicionar_indices(gerar_populacao_mecanistica(seed=seed))
        # Dois grupos com diferentes taxas de falso negativo do sensor.
        rng = np.random.default_rng(seed + 5000)
        grupos = rng.choice(["G1", "G2"], size=len(df))
        for grupo, erro in [("G1", 0.05), ("G2", 0.20)]:
            idx = grupos == grupo
            sub = df.loc[idx].copy()
            sub, _ = aplicar_erro_sensor(sub, erro, seed + (1 if grupo == "G1" else 2))
            op = operating_point_at_fpr(sub["evasao_real"], sub["ire_sensor"], 0.05)
            linhas.append({
                "seed": seed,
                "grupo": grupo,
                "erro_sensor": erro,
                "taxa_sinalizacao_5pct": float((sub["ire_sensor"] >= op["limiar"]).mean()),
                "sensibilidade": op["sensibilidade"],
            })
    return pd.DataFrame(linhas)


def gerar_heatmap(seeds=SEEDS):
    """Varia prevalência e média de c do grupo de evasão.

    O rótulo é gerado por um estado latente binário; a variável c é uma
    observação do estado, não a regra que define o rótulo.
    """
    linhas = []
    prevalencias = np.arange(0.02, 0.201, 0.02)
    medias_c = np.arange(0.35, 0.701, 0.05)
    for prev in prevalencias:
        for c_ep in medias_c:
            for seed in seeds:
                rng = np.random.default_rng(seed + int(prev * 10000) + int(c_ep * 1000))
                n = 5000
                y = rng.random(n) < prev
                estado = y.astype(int)
                # Acesso traz sinal apenas moderado; c é o sinal principal.
                media_a_evasao = np.clip(0.94 - 1.4 * (c_ep - 0.35), 0.25, 0.94)
                a = np.where(estado == 1, rng.normal(media_a_evasao, 0.06, n), rng.normal(0.62, 0.14, n))
                c = np.where(estado == 1, rng.normal(c_ep, 0.10, n), rng.normal(0.82, 0.10, n))
                d = np.where(estado == 1, rng.normal(0.70, 0.10, n), rng.normal(0.72, 0.12, n))
                a = np.clip(a, 0.01, 1); c = np.clip(c, 0, 1); d = np.clip(d, 0, 1)
                f = a * c
                ire = 100 * (0.30 * (1 - a) + 0.35 * (1 - c) + 0.35 * (1 - d))
                sem = 100 * (0.50 * (1 - c) + 0.50 * (1 - d))
                auc_ire = auc_rank(y, ire)
                auc_sem = auc_rank(y, sem)
                linhas.append({
                    "prevalencia": prev,
                    "c_medio_evasao": c_ep,
                    "seed": seed,
                    "auc_ire": auc_ire,
                    "auc_sem_acesso": auc_sem,
                    "delta_auc": auc_ire - auc_sem,
                })
    return pd.DataFrame(linhas)


def avaliar_suavizacao(seed=42):
    df = gerar_populacao_mecanistica(seed=seed)
    # Reconstrói contagens a partir de uma janela de 80 dias.
    dias_campus = np.maximum(np.rint(df["a"] * 80).astype(int), 0)
    presencas_aula = np.minimum(np.rint(df["f"] * 80).astype(int), dias_campus)
    alpha, beta = 1.0, 1.0
    c_suave = np.array([
        frequencia_condicional_contagens(int(f), int(a), alpha, beta)
        for f, a in zip(presencas_aula, dias_campus)
    ])
    df["c_suavizado"] = c_suave
    df["ire_suavizado"] = [calcular_ire(a, c, d) for a, c, d in zip(df["a"], df["c_suavizado"], df["d"])]
    return df[["id_estudante", "a", "c", "c_suavizado", "ire", "ire_suavizado", "evasao_real"]]


def resumir_intervalos(df, grupo_cols, valor_col):
    return (
        df.groupby(grupo_cols)[valor_col]
        .agg(media="mean", minimo="min", maximo="max", dp="std")
        .reset_index()
    )


def main(saida="resultados_melhorias"):
    out = Path(saida)
    out.mkdir(parents=True, exist_ok=True)

    parcial = avaliar_evasao_parcial()
    parcial.to_csv(out / "evasao_parcial.csv", index=False)
    parcial.groupby("pontuacao").agg(
        AUC_media=("AUC", "mean"), AUC_min=("AUC", "min"), AUC_max=("AUC", "max"),
        EP_acima_33_media=("EP_acima_33", "mean"),
        demais_acima_33_media=("demais_acima_33", "mean")
    ).reset_index().to_csv(out / "evasao_parcial_resumo.csv", index=False)

    taxas = avaliacao_multissemente()
    taxas.to_csv(out / "taxas_equivalentes.csv", index=False)
    resumir_intervalos(taxas, ["estrutura", "indice"], "sensibilidade_FPR_alvo").to_csv(out / "taxas_equivalentes_intervalos.csv", index=False)

    sensor = avaliar_erro_sensor()
    sensor.to_csv(out / "erro_sensor.csv", index=False)
    resumir_intervalos(sensor, ["erro_sensor"], "sensibilidade_5pct").to_csv(out / "erro_sensor_intervalos.csv", index=False)

    bias = avaliar_bias_grupos()
    bias.to_csv(out / "bias_grupos.csv", index=False)

    heat = gerar_heatmap()
    heat.to_csv(out / "heatmap_prevalencia_c.csv", index=False)
    heat.groupby(["prevalencia", "c_medio_evasao"]).agg(delta_auc_media=("delta_auc", "mean"), delta_auc_min=("delta_auc", "min"), delta_auc_max=("delta_auc", "max")).reset_index().to_csv(out / "heatmap_prevalencia_c_resumo.csv", index=False)

    suav = avaliar_suavizacao()
    suav.to_csv(out / "suavizacao_pseudocontagens.csv", index=False)

    print(f"Resultados gravados em: {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--saida", default="resultados_melhorias")
    args = parser.parse_args()
    main(args.saida)
