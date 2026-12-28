"""Caracterização da população-base e sensibilidade a pesos e limiares.

Corresponde às Seções 4.1 e 4.2 do artigo. Lê a população gerada por
`main.py 42` e regenera em memória as demais sementes de estabilidade.

Saídas (em --saida):
- populacao_base_faixas.csv: distribuição por faixa do IRE (Tabela 3);
- populacao_base_descritivas.csv e populacao_base_correlacoes.csv (Tabela 4);
- populacao_base_comparacao.csv: IRE contra a formulação agregada (IREf);
- sensibilidade_pesos.csv: resumo dos cenários (Tabela 5);
- sensibilidade_pesos_grade.csv: cada combinação de pesos avaliada;
- estabilidade_sementes.csv: proporção de alto risco por semente.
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

from config import IRE_LIMIAR_BAIXO, IRE_LIMIAR_MEDIO
from formulacoes import escore_fixo, variaveis
from main import gerar_populacao_base
from metricas import spearman

SEMENTE_BASE = 42
SEMENTES_ESTABILIDADE = [1, 7, 42, 123, 2024]
MEDIDAS = {
    "a": "taxa_acesso",
    "c": "taxa_frequencia_condicional",
    "f": "taxa_frequencia",
    "d": "desempenho",
}


def faixas(ire, deslocamento=0):
    """0 = baixo, 1 = médio, 2 = alto."""
    limites = [IRE_LIMIAR_BAIXO + deslocamento, IRE_LIMIAR_MEDIO + deslocamento]
    return np.digitize(np.round(ire, 2), limites, right=True)


def grade_pesos():
    """Pesos (wa, wc, wd) >= 0,10, com passo 0,05 e soma 1.

    Contas em múltiplos inteiros de 0,05, para evitar erro de arredondamento.
    """
    linhas = []
    for wa in range(2, 17):
        for wc in range(2, 19 - wa):
            wd = 20 - wa - wc
            admissivel = 4 <= wa <= 8 and abs(wc - wd) <= 2
            linhas.append((wa / 20, wc / 20, wd / 20, admissivel))
    return pd.DataFrame(linhas, columns=["peso_acesso", "peso_frequencia", "peso_desempenho", "admissivel"])


def avaliar_grade(X, ire):
    ref = faixas(ire)
    grade = grade_pesos()
    escores = [100 * X @ w for w in grade.iloc[:, :3].to_numpy()]
    grade["alto_risco_pct"] = [100 * np.mean(faixas(e) == 2) for e in escores]
    grade["reclassificacao_pct"] = [100 * np.mean(faixas(e) != ref) for e in escores]
    grade["spearman"] = [spearman(e, ire) for e in escores]
    return grade


def resumir_cenarios(grade, X, medidas, ire):
    ref = faixas(ire)
    linhas = []

    def adicionar(cenario, alto, reclass=np.nan, rho=np.nan):
        linhas.append({"cenario": cenario, "alto_risco_min_pct": np.min(alto),
                       "alto_risco_max_pct": np.max(alto),
                       "reclassificacao_max_pct": reclass, "spearman_min": rho})

    admissivel = grade[grade["admissivel"]]
    for nome, g in [(f"Região admissível ({len(admissivel)})", admissivel),
                    (f"Simplex ampliado ({len(grade)})", grade)]:
        adicionar(nome, g["alto_risco_pct"], g["reclassificacao_pct"].max(), g["spearman"].min())

    alternativas = {
        "Pesos iguais": X.mean(axis=1),
        "Sem acesso (F0)": escore_fixo("F0", **medidas),
        "Frequência condicional (F0b)": escore_fixo("F0b", **medidas),
        "Somente desempenho": 1 - medidas["d"],
    }
    for nome, escore in alternativas.items():
        e = 100 * escore
        adicionar(nome, 100 * np.mean(faixas(e) == 2), 100 * np.mean(faixas(e) != ref), spearman(e, ire))

    for desl in (3, 5):
        adicionar(f"Limiares ±{desl}", [100 * np.mean(faixas(ire, s * desl) == 2) for s in (-1, 1)])
    return pd.DataFrame(linhas)


def caracterizar(tabela, out: Path):
    cont = tabela["risco_evasao"].value_counts().reindex(["BAIXO", "MEDIO", "ALTO"], fill_value=0)
    pd.DataFrame({"faixa": cont.index, "n": cont.values, "pct": 100 * cont.values / len(tabela)}).to_csv(
        out / "populacao_base_faixas.csv", index=False)

    colunas = list(MEDIDAS.values())
    tabela[colunas + ["ire", "ire_agregado"]].agg(["mean", "std"]).T.rename_axis("variavel").to_csv(
        out / "populacao_base_descritivas.csv")
    tabela[colunas].corr().rename_axis("variavel").to_csv(out / "populacao_base_correlacoes.csv")

    f_ire, f_agr = faixas(tabela["ire"]), faixas(tabela["ire_agregado"])
    pd.DataFrame([{
        "alto_risco_ire_pct": 100 * np.mean(f_ire == 2),
        "alto_risco_agregado_pct": 100 * np.mean(f_agr == 2),
        "spearman": spearman(tabela["ire"], tabela["ire_agregado"]),
        "mudaram_de_faixa_pct": 100 * np.mean(f_ire != f_agr),
        "faixa_maior_no_ire_pct": 100 * np.mean(f_ire > f_agr),
    }]).to_csv(out / "populacao_base_comparacao.csv", index=False)


def estabilidade(tabela_base):
    linhas = []
    for seed in SEMENTES_ESTABILIDADE:
        t = tabela_base if seed == SEMENTE_BASE else gerar_populacao_base(seed)["tabela_risco"]
        pct = t["risco_evasao"].value_counts(normalize=True) * 100
        linhas.append({"seed": seed, "baixo_pct": pct.get("BAIXO", 0), "medio_pct": pct.get("MEDIO", 0),
                       "alto_pct": pct.get("ALTO", 0), "ire_medio": t["ire"].mean()})
    return pd.DataFrame(linhas)


def main(saida="resultados_melhorias"):
    out = Path(saida)
    out.mkdir(parents=True, exist_ok=True)
    origem = PROJECT_ROOT / "dados" / f"seed_{SEMENTE_BASE}" / "tabela_risco_evasao.csv"
    if not origem.exists():
        sys.exit(f"Arquivo não encontrado: {origem}. Execute antes: python main.py {SEMENTE_BASE}")
    tabela = pd.read_csv(origem)

    caracterizar(tabela, out)

    medidas = {k: tabela[col].to_numpy() for k, col in MEDIDAS.items()}
    X = variaveis("F1", **medidas)
    ire = tabela["ire"].to_numpy()
    grade = avaliar_grade(X, ire)
    grade.to_csv(out / "sensibilidade_pesos_grade.csv", index=False)
    resumo = resumir_cenarios(grade, X, medidas, ire)
    resumo.to_csv(out / "sensibilidade_pesos.csv", index=False)
    print(resumo.round(3).to_string(index=False))

    est = estabilidade(tabela)
    est.to_csv(out / "estabilidade_sementes.csv", index=False)
    print(est.round(2).to_string(index=False))
    print(f"Resultados gravados em: {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--saida", default="resultados_melhorias")
    main(parser.parse_args().saida)
