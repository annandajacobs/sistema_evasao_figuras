"""Geração automática das figuras.

Uso:
    python analises/figuras_melhorias.py
    python analises/figuras_melhorias.py --dados resultados_melhorias --saida figuras

As figuras são salvas em PNG (300 dpi) e SVG.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.constrained_layout.use": True,
})


def salvar(fig, saida: Path, nome: str):
    fig.savefig(saida / f"{nome}.png", bbox_inches="tight")
    fig.savefig(saida / f"{nome}.svg", bbox_inches="tight")
    plt.close(fig)


def fig_01_fpr(dados: Path, saida: Path):
    df = pd.read_csv(dados / "taxas_equivalentes.csv")
    # Média nas sementes para cada índice/estrutura.
    g = (df.groupby(["estrutura", "indice"], as_index=False)
           .agg(AUC=("AUC", "mean"), sensibilidade=("sensibilidade_FPR_alvo", "mean")))

    nomes = {"estado_compartilhado": "Estado compartilhado", "ruido_independente": "Ruído independente"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    largura = .38
    for k, (estrutura, sub) in enumerate(g.groupby("estrutura")):
        x = np.arange(len(sub))
        for ax, col in zip(axes, ["AUC", "sensibilidade"]):
            ax.bar(x + (k - .5) * largura, sub[col], width=largura, label=nomes[estrutura])
            ax.set_xticks(x, sub["indice"])

    axes[0].set_title("AUC por formulação")
    axes[0].set_ylabel("AUC")
    axes[0].set_ylim(0.5, 1.0)
    axes[0].grid(alpha=.25)
    axes[1].set_title("Sensibilidade em FPR fixado")
    axes[1].set_ylabel("Sensibilidade em FPR = 5%")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=.25)
    axes[1].legend(title="Estrutura")
    fig.suptitle("Comparação em ponto operacional equivalente")
    salvar(fig, saida, "fig_01_fpr_equivalente")


def fig_02_sensor(dados: Path, saida: Path):
    df = pd.read_csv(dados / "erro_sensor.csv")
    df = (df.groupby(["reconciliado", "erro_sensor"], as_index=False)
            .agg(erro_abs_a=("erro_abs_a", "mean"),
                 erro_abs_c=("erro_abs_c", "mean"),
                 spearman_ire=("spearman_ire", "mean"),
                 sensibilidade_5pct=("sensibilidade_5pct", "mean")))
    metricas = [
        ("erro_abs_a", "Erro absoluto em acesso"),
        ("erro_abs_c", "Erro absoluto em frequência condicional"),
        ("spearman_ire", "Spearman do ranking do IRE"),
        ("sensibilidade_5pct", "Sensibilidade em FPR = 5%"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (col, titulo) in zip(axes.flat, metricas):
        for reconciliado, sub in df.groupby("reconciliado"):
            rotulo = "acesso reconciliado com f" if reconciliado else "sem reconciliação"
            ax.plot(sub["erro_sensor"] * 100, sub[col], marker="o", label=rotulo)
        ax.set_title(titulo)
        ax.set_xlabel("Erro do sensor (%)")
        ax.grid(alpha=.25)
        if "Spearman" in titulo:
            ax.set_ylim(0, 1.01)
        if "Sensibilidade" in titulo:
            ax.set_ylim(0, 1.01)
    axes[0, 0].set_ylabel("Erro")
    axes[0, 1].set_ylabel("Erro")
    axes[1, 0].set_ylabel("Correlação")
    axes[1, 1].set_ylabel("Proporção")
    axes[0, 0].legend()
    fig.suptitle("Sensibilidade do IRE ao erro de medição do sensor")
    salvar(fig, saida, "fig_02_erro_sensor")


def fig_03_grupos(dados: Path, saida: Path):
    df = pd.read_csv(dados / "bias_grupos.csv")
    g = df.groupby(["tipo_limiar", "grupo"])[["taxa_sinalizacao", "sensibilidade"]].mean() * 100
    rotulos = {"G1": "Erro de 5%", "G2": "Erro de 20%"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    largura = .38
    for k, (grupo, rotulo) in enumerate(rotulos.items()):
        sub = g.xs(grupo, level="grupo").loc[["por_grupo", "unico"]]
        x = np.arange(2) + (k - .5) * largura
        for ax, col in zip(axes, g.columns):
            ax.bar_label(ax.bar(x, sub[col], width=largura, label=rotulo), fmt="%.1f")
    axes[0].set_title("Taxa de sinalização")
    axes[0].set_ylabel("Estudantes sinalizados (%)")
    axes[1].set_title("Sensibilidade dentro do grupo")
    axes[1].set_ylabel("Sensibilidade (%)")
    for ax in axes:
        ax.set_xticks([0, 1], ["Limiar por grupo", "Limiar único"])
        ax.margins(y=.35)
        ax.grid(axis="y", alpha=.25)
    axes[1].legend(title="Sensor", loc="upper right", ncols=2)
    fig.suptitle("Efeito de erro desigual entre grupos em FPR de referência = 5%")
    salvar(fig, saida, "fig_03_erro_desigual_grupos")


def fig_04_mapa(dados: Path, saida: Path):
    """Figura 1 do artigo: delta AUC na grade, por estrutura e formulação."""
    df = pd.read_csv(dados / "formulacoes_mapa.csv")
    df = df[df["referencia"] == "F0"]
    paineis = [
        ("F1", "fixos", "F1 (IRE, razão) pesos fixos vs. F0"),
        ("F1", "ajustados", "F1 (IRE, razão) pesos ajustados vs. F0"),
        ("F2", "fixos", "F2 (agregada) pesos fixos vs. F0"),
    ]
    estruturas = [("ruido_independente", "Ruído independente"),
                  ("fator_compartilhado", "Fator compartilhado")]
    simbolos = {"ganho": "+", "perda": "−", "neutro": "·"}

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True, sharey=True)
    for linha, (estrutura, nome_estrutura) in zip(axes, estruturas):
        for ax, (formulacao, pesos, titulo) in zip(linha, paineis):
            sub = df[(df["estrutura"] == estrutura) & (df["formulacao"] == formulacao) & (df["pesos"] == pesos)]
            z = sub.pivot(index="delta_a", columns="c_evasao", values="delta_auc")
            r = sub.pivot(index="delta_a", columns="c_evasao", values="regime")
            im = ax.imshow(z, origin="lower", aspect="auto", cmap="RdBu", vmin=-0.3, vmax=0.3)
            ax.set_xticks(np.arange(z.shape[1]), [f"{v:.2f}" for v in z.columns])
            ax.set_yticks(np.arange(z.shape[0]), [f"{v:+.1f}" if v else "0" for v in z.index])
            ax.set_title(f"{nome_estrutura}\n{titulo}", fontsize=10)
            for i in range(z.shape[0]):
                for j in range(z.shape[1]):
                    cor = "white" if abs(z.iat[i, j]) > 0.18 else "black"
                    ax.text(j, i, simbolos[r.iat[i, j]], ha="center", va="center", color=cor)
        linha[0].set_ylabel("Δa = a(evasão) − a(demais)")
    for ax in axes[1]:
        ax.set_xlabel("c médio do grupo de evasão")
    fig.colorbar(im, ax=axes, label="ΔAUC médio (20 sementes)", extend="both", shrink=0.8)
    fig.suptitle("Efeito de incorporar o acesso (+ ganho, − perda, · neutro; IC 95% bootstrap e |ΔAUC| > 0,01)")
    salvar(fig, saida, "fig_04_mapa_condicoes")


def fig_05_suavizacao(dados: Path, saida: Path):
    df = pd.read_csv(dados / "suavizacao_pseudocontagens.csv")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(df["c"], df["c_suavizado"], s=12, alpha=.35, label="estudantes")
    lim = [0, 1]
    ax.plot(lim, lim, linestyle="--", label="sem suavização")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("c observado")
    ax.set_ylabel("c com pseudocontagens")
    ax.set_title("Efeito da suavização da frequência condicional")
    ax.grid(alpha=.25)
    ax.legend()
    salvar(fig, saida, "fig_05_suavizacao")


def fig_06_distribuicao_base(projeto: Path, saida: Path):
    # Usa a população gerada pela execução principal.
    candidatos = sorted((projeto / "dados").glob("seed_42/tabela_risco_evasao.csv"))
    if not candidatos:
        candidatos = sorted((projeto / "dados").glob("**/tabela_risco_evasao.csv"))
    if not candidatos:
        return
    df = pd.read_csv(candidatos[0])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ordem = ["BAIXO", "MEDIO", "ALTO"]
    cont = df["risco_evasao"].value_counts().reindex(ordem, fill_value=0)
    pct = cont / len(df) * 100
    bars = ax.bar(ordem, pct)
    ax.set_ylabel("Estudantes (%)")
    ax.set_xlabel("Faixa de risco")
    ax.set_title("Distribuição do IRE na população-base (seed 42)")
    ax.set_ylim(0, max(pct) * 1.2)
    ax.grid(axis="y", alpha=.25)
    for bar, valor in zip(bars, pct):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .5,
                f"{valor:.1f}%", ha="center", va="bottom")
    salvar(fig, saida, "fig_06_distribuicao_risco")


def fig_07_variancia_condicional(saida: Path):
    n = 80
    c = .5
    a = np.linspace(.01, .95, 300)
    # Var(c_hat | A) = c(1-c)/(n*a), aproximação binomial condicional.
    sd = np.sqrt(c * (1 - c) / (n * a))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(a, sd)
    ax.set_xlabel("Taxa de acesso a")
    ax.set_ylabel("Desvio-padrão aproximado de c")
    ax.set_title("Instabilidade da frequência condicional quando o acesso é baixo")
    ax.grid(alpha=.25)
    ax.annotate("alta variância", xy=(.04, sd[np.searchsorted(a, .04)]), xytext=(.16, .48),
                arrowprops=dict(arrowstyle="->"))
    salvar(fig, saida, "fig_07_variancia_condicional")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dados", type=Path, default=Path("resultados_melhorias"))
    parser.add_argument("--saida", type=Path, default=Path("figuras"))
    args = parser.parse_args()

    args.saida.mkdir(parents=True, exist_ok=True)
    fig_01_fpr(args.dados, args.saida)
    fig_02_sensor(args.dados, args.saida)
    fig_03_grupos(args.dados, args.saida)
    fig_04_mapa(args.dados, args.saida)
    fig_05_suavizacao(args.dados, args.saida)
    fig_06_distribuicao_base(Path(__file__).resolve().parents[1], args.saida)
    fig_07_variancia_condicional(args.saida)

    print(f"Figuras geradas em: {args.saida.resolve()}")
    for p in sorted(args.saida.glob("*.png")):
        print(f" - {p.name}")


if __name__ == "__main__":
    main()
