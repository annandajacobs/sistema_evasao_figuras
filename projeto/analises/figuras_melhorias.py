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



def fig_00_evasao_parcial(dados: Path, saida: Path):
    df = pd.read_csv(dados / "evasao_parcial.csv")
    g = (df.groupby("pontuacao", as_index=False)
           .agg(AUC=("AUC", "mean"),
                ep=("EP_acima_33", "mean"),
                demais=("demais_acima_33", "mean")))
    ordem = ["Apenas desempenho", "IRE sem acesso", "IREf", "IRE"]
    g["ordem"] = g["pontuacao"].map({v:i for i,v in enumerate(ordem)})
    g = g.sort_values("ordem")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    x = np.arange(len(g))
    axes[0].bar(x, g["AUC"])
    axes[0].set_xticks(x, g["pontuacao"], rotation=20, ha="right")
    axes[0].set_ylabel("AUC")
    axes[0].set_ylim(0.45, 1.02)
    axes[0].set_title("Separação da evasão parcial")
    axes[0].grid(axis="y", alpha=.25)
    w = .36
    axes[1].bar(x - w/2, g["ep"] * 100, width=w, label="Evasão parcial")
    axes[1].bar(x + w/2, g["demais"] * 100, width=w, label="Demais")
    axes[1].set_xticks(x, g["pontuacao"], rotation=20, ha="right")
    axes[1].set_ylabel("Classificados acima de IRE = 33 (%)")
    axes[1].set_title("Sinalização no limiar convencional")
    axes[1].grid(axis="y", alpha=.25)
    axes[1].legend()
    fig.suptitle("Cenário de evasão parcial em estrato de desempenho normal")
    salvar(fig, saida, "fig_00_evasao_parcial")


def fig_01_fpr(dados: Path, saida: Path):
    df = pd.read_csv(dados / "taxas_equivalentes.csv")
    # Média nas sementes para cada índice/estrutura.
    g = (df.groupby(["estrutura", "indice"], as_index=False)
           .agg(AUC=("AUC", "mean"), sensibilidade=("sensibilidade_FPR_alvo", "mean")))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for estrutura, sub in g.groupby("estrutura"):
        x = np.arange(len(sub))
        axes[0].plot(x, sub["AUC"], marker="o", label=estrutura)
        axes[1].plot(x, sub["sensibilidade"], marker="o", label=estrutura)
        axes[0].set_xticks(x, sub["indice"], rotation=25, ha="right")
        axes[1].set_xticks(x, sub["indice"], rotation=25, ha="right")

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
    df = (df.groupby("erro_sensor", as_index=False)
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
        sub = df[df["erro_sensor"].notna()].sort_values("erro_sensor")
        x = sub["erro_sensor"] * 100
        ax.plot(x, sub[col], marker="o", label="média")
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
    g = (df.groupby(["erro_sensor", "grupo"], as_index=False)
           .agg(taxa=("taxa_sinalizacao_5pct", "mean"),
                sensibilidade=("sensibilidade", "mean")))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for grupo, sub in g.groupby("grupo"):
        sub = sub.sort_values("erro_sensor")
        x = sub["erro_sensor"] * 100
        axes[0].plot(x, sub["taxa"], marker="o", label=grupo)
        axes[1].plot(x, sub["sensibilidade"], marker="o", label=grupo)
    axes[0].set_title("Taxa de sinalização")
    axes[0].set_ylabel("Proporção sinalizada")
    axes[1].set_title("Sensibilidade dentro do grupo")
    axes[1].set_ylabel("Sensibilidade")
    for ax in axes:
        ax.set_xlabel("Erro do sensor (%)")
        ax.grid(alpha=.25)
        ax.legend(title="Grupo")
    fig.suptitle("Efeito de erro desigual entre grupos em FPR de referência = 5%")
    salvar(fig, saida, "fig_03_erro_desigual_grupos")

def fig_04_heatmap(dados: Path, saida: Path):
    df = pd.read_csv(dados / "heatmap_prevalencia_c_resumo.csv")
    p = np.sort(df["prevalencia"].unique())
    c = np.sort(df["c_medio_evasao"].unique())
    z = df.pivot(index="c_medio_evasao", columns="prevalencia", values="delta_auc_media").reindex(index=c, columns=p).values

    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(z, origin="lower", aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(len(p)), [f"{v*100:.0f}%" for v in p])
    ax.set_yticks(np.arange(len(c)), [f"{v:.2f}" for v in c])
    ax.set_xlabel("Prevalência do grupo de evasão")
    ax.set_ylabel("c médio no grupo de evasão")
    ax.set_title("Variação de AUC: IRE condicional − IRE sem acesso")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("ΔAUC")
    # Marcação textual para facilitar leitura
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            if np.isfinite(z[i, j]):
                ax.text(j, i, f"{z[i,j]:+.2f}", ha="center", va="center", fontsize=7)
    salvar(fig, saida, "fig_04_heatmap_prevalencia_c")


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
    fig_00_evasao_parcial(args.dados, args.saida)
    fig_01_fpr(args.dados, args.saida)
    fig_02_sensor(args.dados, args.saida)
    fig_03_grupos(args.dados, args.saida)
    fig_04_heatmap(args.dados, args.saida)
    fig_05_suavizacao(args.dados, args.saida)
    fig_06_distribuicao_base(Path(__file__).resolve().parents[1], args.saida)
    fig_07_variancia_condicional(args.saida)

    print(f"Figuras geradas em: {args.saida.resolve()}")
    for p in sorted(args.saida.glob("*.png")):
        print(f" - {p.name}")


if __name__ == "__main__":
    main()
