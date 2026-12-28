"""Mapa de condições: quando o acesso altera a discriminação (Seções 4.3 a 4.5).

Saídas (em --saida):
- formulacoes_replicas.csv: uma linha por estrutura, célula, semente, pesos e escore;
- formulacoes_mapa.csv: delta AUC médio, IC de 95% e regime por célula;
- formulacoes_regimes.csv: contagem de ganho/neutro/perda (Tabela 7);
- formulacoes_sinal_delta_a.csv: efeitos agrupados pelo sinal de delta_a;
- sensibilidade_limite_auc.csv: ganhos com limites de 0,005, 0,01 e 0,02;
- equivalencia_f2_f3.csv e equivalencia_f1_f2.csv: pesos ajustados (Seção 4.4);
- controle_fpr.csv: FPR observado no teste;
- coeficiente_acesso.csv: sinal do coeficiente de (1-a) (Tabela 8);
- prevalencia.csv: verificação com prevalências de 2% a 20%.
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

from formulacoes import PESOS_FIXOS, ajustar_logistica, escore_fixo, variaveis
from gerador_grade import D_EVASAO, ESTRUTURAS, PREVALENCIA, gerar_populacao_grade
from metricas import auc, limiar_fpr, spearman, taxas

DELTAS_A = [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]
C_EVASAO = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
SEMENTES = range(1000, 1020)
PREVALENCIAS = [0.02, 0.05, 0.08, 0.12, 0.20]

LIMITE_AUC = 0.01
FPR_MAX = 0.05
N_BOOTSTRAP = 2000
SEMENTE_BOOTSTRAP = 0

AJUSTADAS = ("F0", "F1", "F2", "F3")
CELULA = ["estrutura", "delta_a", "c_evasao"]


def dividir_estratificado(y, rng):
    """Índices de treino (60%), validação (20%) e teste (20%), por desfecho."""
    partes = ([], [], [])
    for classe in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == classe))
        n1, n2 = round(0.6 * len(idx)), round(0.8 * len(idx))
        for parte, bloco in zip(partes, np.split(idx, [n1, n2])):
            parte.append(bloco)
    return tuple(np.concatenate(p) for p in partes)


def avaliar_replica(seed, delta_a, c_evasao, estrutura, prevalencia=PREVALENCIA,
                    d_evasao=D_EVASAO):
    """Avalia todos os escores em uma réplica.

    Retorna as métricas no teste e a correlação de Spearman entre F2 e F3 ajustadas.
    """
    rng = np.random.default_rng(seed)
    df = gerar_populacao_grade(rng, delta_a, c_evasao, estrutura, prevalencia,
                               d_evasao=d_evasao)
    y = df["y"].to_numpy()
    medidas = [df[v].to_numpy() for v in ("a", "f", "c", "d")]
    treino, valid, teste = dividir_estratificado(y, rng)

    escores = {("fixos", f): (escore_fixo(f, *medidas), np.nan) for f in PESOS_FIXOS}
    for f in AJUSTADAS:
        X = variaveis(f, *medidas)
        beta = ajustar_logistica(X[treino], y[treino])
        # Só F1, F2 e F3 têm o termo (1-a), sempre na primeira coluna.
        escores[("ajustados", f)] = (X @ beta[1:], beta[1] if f != "F0" else np.nan)

    linhas = []
    for (pesos, f), (s, coef) in escores.items():
        limiar = limiar_fpr(y[valid], s[valid], FPR_MAX)
        sens, fpr = taxas(y[teste], s[teste], limiar)
        linhas.append({
            "estrutura": estrutura, "delta_a": delta_a, "c_evasao": c_evasao,
            "prevalencia": prevalencia, "seed": seed, "pesos": pesos, "formulacao": f,
            "auc": auc(y[teste], s[teste]), "sensibilidade": sens, "fpr": fpr,
            "coef_acesso": coef,
        })
    rho = spearman(escores[("ajustados", "F2")][0][teste], escores[("ajustados", "F3")][0][teste])
    return linhas, rho


def executar_grade(d_evasao=D_EVASAO):
    linhas, rhos = [], []
    for estrutura in ESTRUTURAS:
        for delta_a in DELTAS_A:
            for c in C_EVASAO:
                for seed in SEMENTES:
                    r, rho = avaliar_replica(seed, delta_a, c, estrutura, d_evasao=d_evasao)
                    linhas.extend(r)
                    rhos.append({"estrutura": estrutura, "delta_a": delta_a, "c_evasao": c,
                                 "seed": seed, "spearman": rho})
        print(f"  grade concluída: {estrutura}", flush=True)
    return pd.DataFrame(linhas), pd.DataFrame(rhos)


def diferencas_pareadas(replicas, referencia="F0"):
    """Delta de AUC e sensibilidade contra a referência com o mesmo tipo de pesos."""
    chave = CELULA + ["prevalencia", "seed", "pesos"]
    ref = replicas.loc[replicas["formulacao"] == referencia, chave + ["auc", "sensibilidade"]]
    m = replicas[replicas["formulacao"] != referencia].merge(ref, on=chave, suffixes=("", "_ref"))
    m["delta_auc"] = m["auc"] - m["auc_ref"]
    m["delta_sens"] = m["sensibilidade"] - m["sensibilidade_ref"]
    m["referencia"] = referencia
    return m


def regime(media, ic_inf, ic_sup, limite=LIMITE_AUC):
    return np.select(
        [(ic_inf > 0) & (media > limite), (ic_sup < 0) & (media < -limite)],
        ["ganho", "perda"], default="neutro",
    )


def resumir_celulas(dif):
    """Média, IC de 95% por bootstrap percentílico e regime de cada célula."""
    rng = np.random.default_rng(SEMENTE_BOOTSTRAP)
    linhas = []
    for chave, g in dif.groupby(["referencia", "pesos", "formulacao"] + CELULA, sort=True):
        v = g["delta_auc"].to_numpy()
        medias = v[rng.integers(0, len(v), (N_BOOTSTRAP, len(v)))].mean(axis=1)
        inf, sup = np.percentile(medias, [2.5, 97.5])
        linhas.append((*chave, g["auc"].mean(), g["auc_ref"].mean(), v.mean(), inf, sup,
                       g["delta_sens"].mean()))
    out = pd.DataFrame(linhas, columns=["referencia", "pesos", "formulacao"] + CELULA + [
        "auc", "auc_ref", "delta_auc", "ic_inf", "ic_sup", "delta_sens"])
    out["regime"] = regime(out["delta_auc"], out["ic_inf"], out["ic_sup"])
    return out


def contar_regimes(mapa):
    chave = ["referencia", "formulacao", "pesos", "estrutura"]
    return (mapa.groupby(chave)["regime"].value_counts().unstack(fill_value=0)
            .reindex(columns=["ganho", "neutro", "perda"], fill_value=0).reset_index())


def resumir_sinal(dif):
    d = dif.assign(sinal_delta_a=np.sign(dif["delta_a"]).astype(int))
    return (d.groupby(["pesos", "formulacao", "sinal_delta_a"])[["delta_auc", "delta_sens"]]
            .mean().reset_index())


def sensibilidade_limite(mapa):
    f1 = mapa[(mapa["referencia"] == "F0") & (mapa["pesos"] == "ajustados") & (mapa["formulacao"] == "F1")]
    linhas = []
    for limite in (0.005, 0.01, 0.02):
        r = regime(f1["delta_auc"], f1["ic_inf"], f1["ic_sup"], limite)
        linhas.append({
            "limite": limite, "ganhos": int((r == "ganho").sum()),
            "ganhos_delta_a_nao_negativo": int(((r == "ganho") & (f1["delta_a"] >= 0)).sum()),
            "perdas": int((r == "perda").sum()),
        })
    return pd.DataFrame(linhas)


def comparar_ajustadas(replicas, x, z):
    chave = CELULA + ["seed"]
    aj = replicas[replicas["pesos"] == "ajustados"]
    t = aj.pivot(index=chave, columns="formulacao", values="auc")
    return (t[x] - t[z]).rename("diferenca_auc").reset_index()


def equivalencia_f2_f3(replicas, rhos):
    dif = comparar_ajustadas(replicas, "F2", "F3")["diferenca_auc"].abs()
    return pd.DataFrame([{
        "replicas": len(rhos), "spearman_min": rhos["spearman"].min(),
        "spearman_media": rhos["spearman"].mean(), "dif_auc_abs_max": dif.max(),
    }])


def equivalencia_f1_f2(replicas):
    dif = comparar_ajustadas(replicas, "F1", "F2")
    linhas = []
    for estrutura, g in dif.groupby("estrutura"):
        celula = g.groupby(["delta_a", "c_evasao"])["diferenca_auc"].mean()
        por_delta = g.groupby("delta_a")["diferenca_auc"]
        vitorias = por_delta.apply(lambda v: (v > 0).mean())
        linhas.append({
            "estrutura": estrutura, "dif_media": g["diferenca_auc"].mean(),
            "dif_abs_max_celula": celula.abs().max(),
            "dif_abs_max_replica": g["diferenca_auc"].abs().max(),
            "menor_media_por_delta_a": por_delta.mean().min(),
            "prop_f1_melhor_min": vitorias.min(), "prop_f1_melhor_max": vitorias.max(),
        })
    return pd.DataFrame(linhas)


def controle_fpr(replicas):
    return (replicas.groupby(["pesos", "formulacao"])["fpr"]
            .agg(fpr_medio="mean", prop_acima_5pct=lambda v: (v > FPR_MAX).mean(), fpr_max="max")
            .reset_index())


def coeficiente_acesso(replicas):
    """Tabela 8: ruído independente, 10 primeiras sementes da grade."""
    r = replicas[
        (replicas["estrutura"] == "ruido_independente") & (replicas["pesos"] == "ajustados")
        & (replicas["formulacao"] == "F1") & replicas["delta_a"].isin([-0.3, 0.0, 0.3])
        & replicas["c_evasao"].isin([0.5, 0.7]) & (replicas["seed"] < SEMENTES[0] + 10)
    ]
    return (r.groupby(["delta_a", "c_evasao"])["coef_acesso"]
            .agg(media="mean", minimo="min", maximo="max",
                 positivos=lambda v: int((v > 0).sum()), negativos=lambda v: int((v < 0).sum()))
            .reset_index())


def verificar_prevalencia():
    linhas = []
    for prevalencia in PREVALENCIAS:
        for seed in SEMENTES:
            r, _ = avaliar_replica(seed, -0.15, 0.50, "ruido_independente", prevalencia)
            linhas.extend(r)
    dif = diferencas_pareadas(pd.DataFrame(linhas))
    return (dif.groupby(["prevalencia", "pesos", "formulacao"])[["delta_auc", "delta_sens"]]
            .mean().reset_index())


def main(saida="resultados_melhorias"):
    out = Path(saida)
    out.mkdir(parents=True, exist_ok=True)

    replicas, rhos = executar_grade()
    dif = diferencas_pareadas(replicas)
    fixos = replicas[replicas["pesos"] == "fixos"]
    dif_f0b = diferencas_pareadas(fixos[fixos["formulacao"].isin(["F1", "F0b"])], "F0b")
    mapa = resumir_celulas(pd.concat([dif, dif_f0b], ignore_index=True))

    tabelas = {
        "formulacoes_replicas": replicas,
        "formulacoes_mapa": mapa,
        "formulacoes_regimes": contar_regimes(mapa),
        "formulacoes_sinal_delta_a": resumir_sinal(dif),
        "sensibilidade_limite_auc": sensibilidade_limite(mapa),
        "equivalencia_f2_f3": equivalencia_f2_f3(replicas, rhos),
        "equivalencia_f1_f2": equivalencia_f1_f2(replicas),
        "controle_fpr": controle_fpr(replicas),
        "coeficiente_acesso": coeficiente_acesso(replicas),
        "prevalencia": verificar_prevalencia(),
    }
    for nome, tabela in tabelas.items():
        tabela.to_csv(out / f"{nome}.csv", index=False)

    print(tabelas["formulacoes_regimes"].to_string(index=False))
    print(f"Mapa de condições gravado em: {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--saida", default="resultados_melhorias")
    main(parser.parse_args().saida)
