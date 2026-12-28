import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

st.set_page_config(
    page_title="Sistema de Prevenção à Evasão",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3 {
    font-family: 'Syne', sans-serif !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #0f1117;
    border-right: 1px solid #1e2130;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* Fundo principal */
.stApp {
    background-color: #080b14;
    color: #e2e8f0;
}

/* Cards de métrica */
.metric-card {
    background: linear-gradient(135deg, #13172a 0%, #1a1f35 100%);
    border: 1px solid #2a3050;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 8px;
}

.metric-label {
    font-size: 12px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748b;
    font-family: 'DM Sans', sans-serif;
    margin-bottom: 6px;
}

.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    line-height: 1;
}

.metric-sub {
    font-size: 12px;
    color: #475569;
    margin-top: 4px;
}

/* Badges de risco */
.badge-alto   { background:#ff4d4d22; color:#ff4d4d; border:1px solid #ff4d4d55; padding:2px 10px; border-radius:99px; font-size:12px; font-weight:600; }
.badge-medio  { background:#f5a62322; color:#f5a623; border:1px solid #f5a62355; padding:2px 10px; border-radius:99px; font-size:12px; font-weight:600; }
.badge-baixo  { background:#22c55e22; color:#22c55e; border:1px solid #22c55e55; padding:2px 10px; border-radius:99px; font-size:12px; font-weight:600; }

/* Título hero */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #60a5fa, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
    margin-bottom: 4px;
}

.hero-sub {
    color: #475569;
    font-size: 0.95rem;
    margin-bottom: 32px;
}

/* Seção */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #94a3b8;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    border-left: 3px solid #3b82f6;
    padding-left: 10px;
    margin: 24px 0 16px 0;
}

/* Ficha do estudante */
.student-card {
    background: linear-gradient(135deg, #13172a, #1a1f35);
    border: 1px solid #2a3050;
    border-radius: 16px;
    padding: 28px;
}

.student-name {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    color: #f1f5f9;
}

.student-info {
    color: #64748b;
    font-size: 0.88rem;
    margin-top: 2px;
}

/* Tabela */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
}

/* Divider */
hr {
    border-color: #1e2130 !important;
}

/* Plotly fundo */
.js-plotly-plot .plotly .bg {
    fill: transparent !important;
}
</style>
""", unsafe_allow_html=True)


CORES_RISCO = {
    "ALTO"  : "#ff4d4d",
    "MEDIO" : "#f5a623",
    "BAIXO" : "#22c55e",
}

PLOTLY_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#94a3b8", family="DM Sans"),
    margin=dict(t=30, b=30, l=10, r=10),
)

@st.cache_data
def carregar_dados(pasta: str):
    p = Path(pasta)
    tabela      = pd.read_csv(p / "tabela_risco_evasao.csv")
    presenca    = pd.read_csv(p / "presenca_campus.csv", parse_dates=["data"])
    frequencia  = pd.read_csv(p / "frequencia.csv", parse_dates=["data_aula"])
    matriculas  = pd.read_csv(p / "matriculas.csv")
    cursos      = pd.read_csv(p / "cursos.csv")
    disciplinas = pd.read_csv(p / "disciplinas.csv")
    return tabela, presenca, frequencia, matriculas, cursos, disciplinas

with st.sidebar:
    st.markdown("## Prevenção à Evasão")
    st.markdown("---")

    pasta = st.text_input(
        "Pasta dos dados",
        value="../dados/seed_42",
        help="Caminho relativo para a pasta gerada pelo main.py",
    )

    st.markdown("---")
    pagina = st.radio(
        "Navegação",
        ["Visão Geral", "Análise de Risco", "Presença no Campus", "Estudante Individual"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Dados sintéticos gerados para fins de demonstração.")

try:
    tabela, presenca, frequencia, matriculas, cursos, disciplinas = carregar_dados(pasta)
except FileNotFoundError:
    st.error(f"Pasta não encontrada: **{pasta}**. Verifique o caminho e rode `python main.py <seed>` primeiro.")
    st.stop()

tabela = tabela.merge(cursos, on="id_curso", how="left")

if pagina == "Visão Geral":

    st.markdown('<div class="hero-title">Visão Geral do Sistema</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Panorama dos estudantes ativos e seus indicadores de risco de evasão.</div>', unsafe_allow_html=True)

    total = len(tabela)
    n_alto  = (tabela["risco_evasao"] == "ALTO").sum()
    n_medio = (tabela["risco_evasao"] == "MEDIO").sum()
    n_baixo = (tabela["risco_evasao"] == "BAIXO").sum()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total de Estudantes</div>
            <div class="metric-value" style="color:#60a5fa">{total:,}</div>
            <div class="metric-sub">ativos em {tabela['ano_ingresso'].max()}</div>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Risco Alto</div>
            <div class="metric-value" style="color:#ff4d4d">{n_alto:,}</div>
            <div class="metric-sub">{n_alto/total:.1%} do total</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Risco Médio</div>
            <div class="metric-value" style="color:#f5a623">{n_medio:,}</div>
            <div class="metric-sub">{n_medio/total:.1%} do total</div>
        </div>""", unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Risco Baixo</div>
            <div class="metric-value" style="color:#22c55e">{n_baixo:,}</div>
            <div class="metric-sub">{n_baixo/total:.1%} do total</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    col_a, col_b = st.columns([1, 2])

    with col_a:
        st.markdown('<div class="section-title">Distribuição de Risco</div>', unsafe_allow_html=True)
        fig_pizza = px.pie(
            names=["Alto", "Médio", "Baixo"],
            values=[n_alto, n_medio, n_baixo],
            color_discrete_sequence=[CORES_RISCO["ALTO"], CORES_RISCO["MEDIO"], CORES_RISCO["BAIXO"]],
            hole=0.6,
        )
        fig_pizza.update_traces(textposition="outside", textinfo="percent+label")
        fig_pizza.update_layout(**PLOTLY_THEME)
        st.plotly_chart(fig_pizza, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-title">Risco por Curso</div>', unsafe_allow_html=True)
        df_curso = tabela.groupby(["nome_curso", "risco_evasao"]).size().reset_index(name="n")
        fig_curso = px.bar(
            df_curso,
            x="nome_curso", y="n", color="risco_evasao",
            color_discrete_map=CORES_RISCO,
            barmode="stack",
            labels={"nome_curso": "Curso", "n": "Estudantes", "risco_evasao": "Risco"},
        )
        fig_curso.update_layout(**PLOTLY_THEME, showlegend=True)
        fig_curso.update_xaxes(tickangle=-25)
        st.plotly_chart(fig_curso, use_container_width=True)

    st.markdown("---")
    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown('<div class="section-title">Distribuição por Cidade</div>', unsafe_allow_html=True)
        df_cidade = tabela.groupby("cidade").size().reset_index(name="n").sort_values("n", ascending=False).head(15)
        fig_cidade = px.bar(
            df_cidade, x="n", y="cidade", orientation="h",
            color="n", color_continuous_scale=["#1e3a5f", "#60a5fa"],
            labels={"n": "Estudantes", "cidade": ""},
        )
        fig_cidade.update_layout(**PLOTLY_THEME, coloraxis_showscale=False)
        st.plotly_chart(fig_cidade, use_container_width=True)

    with col_d:
        st.markdown('<div class="section-title">Maceió vs Outros Municípios</div>', unsafe_allow_html=True)
        tabela["origem"] = tabela["cidade"].apply(lambda c: "Maceió" if c == "Maceió" else "Outro município")
        df_origem = tabela.groupby(["origem", "risco_evasao"]).size().reset_index(name="n")
        fig_origem = px.bar(
            df_origem, x="origem", y="n", color="risco_evasao",
            color_discrete_map=CORES_RISCO, barmode="group",
            labels={"origem": "", "n": "Estudantes", "risco_evasao": "Risco"},
        )
        fig_origem.update_layout(**PLOTLY_THEME)
        st.plotly_chart(fig_origem, use_container_width=True)

elif pagina == "Análise de Risco":

    st.markdown('<div class="hero-title">Análise de Risco</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Explore os fatores que influenciam o risco de evasão de cada estudante.</div>', unsafe_allow_html=True)

    # Filtros
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        filtro_risco = st.multiselect("Risco", ["ALTO", "MEDIO", "BAIXO"], default=["ALTO", "MEDIO", "BAIXO"])
    with col_f2:
        filtro_curso = st.multiselect("Curso", sorted(tabela["nome_curso"].unique()), default=sorted(tabela["nome_curso"].unique()))
    with col_f3:
        filtro_cidade = st.multiselect("Cidade", sorted(tabela["cidade"].unique()), default=sorted(tabela["cidade"].unique()))

    df_filtrado = tabela[
        tabela["risco_evasao"].isin(filtro_risco) &
        tabela["nome_curso"].isin(filtro_curso) &
        tabela["cidade"].isin(filtro_cidade)
    ]

    st.markdown(f"**{len(df_filtrado):,} estudantes** selecionados")
    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-title">Frequência Média por Risco</div>', unsafe_allow_html=True)
        fig_freq = px.box(
            df_filtrado, x="risco_evasao", y="taxa_frequencia",
            color="risco_evasao", color_discrete_map=CORES_RISCO,
            labels={"risco_evasao": "Risco", "taxa_frequencia": "Frequência Média"},
        )
        fig_freq.update_layout(**PLOTLY_THEME, showlegend=False)
        st.plotly_chart(fig_freq, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-title">Média Geral por Risco</div>', unsafe_allow_html=True)
        fig_nota = px.box(
            df_filtrado, x="risco_evasao", y="media_geral",
            color="risco_evasao", color_discrete_map=CORES_RISCO,
            labels={"risco_evasao": "Risco", "media_geral": "Média Geral"},
        )
        fig_nota.update_layout(**PLOTLY_THEME, showlegend=False)
        st.plotly_chart(fig_nota, use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="section-title">Frequência vs Média Geral</div>', unsafe_allow_html=True)
    fig_scatter = px.scatter(
        df_filtrado.sample(min(1000, len(df_filtrado))),
        x="taxa_frequencia_condicional", y="media_geral",
        color="risco_evasao", color_discrete_map=CORES_RISCO,
        opacity=0.6, size_max=6,
        labels={"taxa_frequencia_condicional": "Frequência condicional", "media_geral": "Média Geral", "risco_evasao": "Risco"},
        hover_data=["nome", "nome_curso", "cidade"],
    )
    fig_scatter.update_layout(**PLOTLY_THEME)
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="section-title">Tabela de Estudantes</div>', unsafe_allow_html=True)
    colunas_exibir = ["nome", "nome_curso", "cidade", "taxa_acesso", "taxa_frequencia", "taxa_frequencia_condicional", "media_geral", "reprovacoes_historicas", "risco_evasao"]
    st.dataframe(
        df_filtrado[colunas_exibir].rename(columns={
            "nome": "Nome", "nome_curso": "Curso", "cidade": "Cidade",
            "taxa_acesso": "Acesso Campus", "taxa_frequencia": "Freq. Agregada",
            "taxa_frequencia_condicional": "Freq. Condicional", "media_geral": "Média Geral",
            "reprovacoes_historicas": "Reprovações", "risco_evasao": "Risco",
        }).sort_values("Risco"),
        use_container_width=True, hide_index=True,
    )

elif pagina == "Presença no Campus":

    st.markdown('<div class="hero-title">Presença no Campus</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Acompanhe a evolução da presença física dos estudantes ao longo do ano letivo.</div>', unsafe_allow_html=True)

    presenca_enr = presenca.merge(tabela[["id_estudante", "risco_evasao"]], on="id_estudante", how="left")

    st.markdown('<div class="section-title">Taxa de Presença Diária no Campus</div>', unsafe_allow_html=True)
    df_diario = presenca_enr.groupby("data").apply(
        lambda x: (x["situacao"] == "PRESENTE").sum() / len(x)
    ).reset_index(name="taxa_presenca")

    fig_linha = px.line(
        df_diario, x="data", y="taxa_presenca",
        labels={"data": "Data", "taxa_presenca": "Taxa de Presença"},
        color_discrete_sequence=["#60a5fa"],
    )
    fig_linha.update_traces(line_width=2)
    fig_linha.update_yaxes(tickformat=".0%")
    fig_linha.update_layout(**PLOTLY_THEME)
    st.plotly_chart(fig_linha, use_container_width=True)

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-title">Presença por Nível de Risco</div>', unsafe_allow_html=True)
        df_risco_dia = presenca_enr.groupby(["data", "risco_evasao"]).apply(
            lambda x: (x["situacao"] == "PRESENTE").sum() / len(x)
        ).reset_index(name="taxa")

        fig_risco = px.line(
            df_risco_dia, x="data", y="taxa", color="risco_evasao",
            color_discrete_map=CORES_RISCO,
            labels={"data": "Data", "taxa": "Taxa de Presença", "risco_evasao": "Risco"},
        )
        fig_risco.update_yaxes(tickformat=".0%")
        fig_risco.update_layout(**PLOTLY_THEME)
        st.plotly_chart(fig_risco, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-title">Campus vs Sala de Aula</div>', unsafe_allow_html=True)
        taxa_campus = (presenca["situacao"] == "PRESENTE").mean()
        taxa_sala   = (frequencia["situacao"] == "PRESENTE").mean()

        fig_comp = go.Figure(go.Bar(
            x=["Presença no Campus", "Presença em Sala"],
            y=[taxa_campus, taxa_sala],
            marker_color=["#60a5fa", "#a78bfa"],
            text=[f"{taxa_campus:.1%}", f"{taxa_sala:.1%}"],
            textposition="outside",
        ))
        fig_comp.update_yaxes(tickformat=".0%", range=[0, 1])
        fig_comp.update_layout(**PLOTLY_THEME)
        st.plotly_chart(fig_comp, use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="section-title">Resumo por Estudante (amostra top ausentes)</div>', unsafe_allow_html=True)
    resumo_campus = presenca.groupby("id_estudante").apply(
        lambda x: (x["situacao"] == "PRESENTE").sum() / len(x)
    ).reset_index(name="taxa_presenca_campus")
    resumo_campus = resumo_campus.merge(tabela[["id_estudante", "nome", "risco_evasao", "nome_curso"]], on="id_estudante")
    resumo_campus = resumo_campus[resumo_campus["risco_evasao"] != "DESISTENTE"]
    resumo_campus = resumo_campus.sort_values("taxa_presenca_campus").head(20)

    fig_ausentes = px.bar(
        resumo_campus, x="taxa_presenca_campus", y="nome",
        color="risco_evasao", color_discrete_map=CORES_RISCO,
        orientation="h",
        labels={"taxa_presenca_campus": "Taxa de Presença", "nome": "", "risco_evasao": "Risco"},
    )
    fig_ausentes.update_xaxes(tickformat=".0%")
    fig_ausentes.update_layout(**PLOTLY_THEME, height=500)
    st.plotly_chart(fig_ausentes, use_container_width=True)

elif pagina == "Estudante Individual":

    st.markdown('<div class="hero-title">Ficha do Estudante</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Consulte os indicadores individuais de qualquer estudante.</div>', unsafe_allow_html=True)

    busca = st.text_input("Buscar por nome ou matrícula", placeholder="Ex: João Silva ou 1234567890")

    if busca:
        mask = (
            tabela["nome"].str.contains(busca, case=False, na=False) |
            tabela["matricula"].astype(str).str.contains(busca, na=False)
        )
        resultados = tabela[mask]

        if resultados.empty:
            st.warning("Nenhum estudante encontrado.")
        elif len(resultados) > 1:
            opcoes = resultados.apply(lambda r: f"{r['nome']} — {r['matricula']}", axis=1).tolist()
            escolha = st.selectbox("Mais de um resultado encontrado. Selecione:", opcoes)
            idx = opcoes.index(escolha)
            est = resultados.iloc[idx]
        else:
            est = resultados.iloc[0]

        if "est" in dir():
            risco = est["risco_evasao"]
            cor   = CORES_RISCO[risco]

            st.markdown("---")
            col_info, col_indicadores = st.columns([1, 2])

            with col_info:
                st.markdown(f"""
                <div class="student-card">
                    <div class="student-name">{est['nome']}</div>
                    <div class="student-info">Matrícula: {est['matricula']}</div>
                    <div class="student-info">Curso: {est.get('nome_curso', est['id_curso'])}</div>
                    <div class="student-info">Ingresso: {est['ano_ingresso']}</div>
                    <div class="student-info">Cidade: {est['cidade']}</div>
                    <div class="student-info">Bairro: {est['bairro']}</div>
                    <br>
                    <span class="badge-{'alto' if risco=='ALTO' else 'medio' if risco=='MEDIO' else 'baixo'}">
                        Risco {risco}
                    </span>
                </div>
                """, unsafe_allow_html=True)

            with col_indicadores:
                st.markdown('<div class="section-title">Indicadores</div>', unsafe_allow_html=True)

                i1, i2, i3, i4 = st.columns(4)
                with i1:
                    st.metric("Acesso ao Campus", f"{est['taxa_acesso']:.0%}")
                with i2:
                    st.metric("Freq. Condicional", f"{est['taxa_frequencia_condicional']:.0%}")
                with i3:
                    st.metric("Média Geral", f"{est['media_geral']:.1f}")
                with i4:
                    st.metric("Reprovações", int(est["reprovacoes_historicas"]))

                val_risco = {"BAIXO": 20, "MEDIO": 60, "ALTO": 90}[risco]
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=val_risco,
                    gauge=dict(
                        axis=dict(range=[0, 100], tickvals=[0, 33, 66, 100],
                                  ticktext=["", "Baixo", "Médio", "Alto"], tickcolor="#475569"),
                        bar=dict(color=cor, thickness=0.3),
                        bgcolor="rgba(0,0,0,0)",
                        steps=[
                            dict(range=[0, 33],  color="#22c55e"),
                            dict(range=[33, 66], color="#f5a623"),
                            dict(range=[66, 100], color="#ff4d4d"),
                        ],
                        borderwidth=0,
                    ),
                    number=dict(),
                ))
                fig_gauge.update_layout(**PLOTLY_THEME, height=220)
                st.plotly_chart(fig_gauge, use_container_width=True)

            st.markdown("---")
            st.markdown('<div class="section-title">Presença no Campus ao Longo do Ano</div>', unsafe_allow_html=True)

            pres_est = presenca[presenca["id_estudante"] == est["id_estudante"]].copy()
            pres_est["presente"] = (pres_est["situacao"] == "PRESENTE").astype(int)
            pres_est = pres_est.sort_values("data")
            pres_est["media_movel"] = pres_est["presente"].rolling(10, min_periods=1).mean()

            fig_pres = go.Figure()
            fig_pres.add_trace(go.Scatter(
                x=pres_est["data"], y=pres_est["media_movel"],
                fill="tozeroy", line=dict(color=cor, width=2),
                fillcolor=f"{cor}", name="Presença (média móvel 10d)",
            ))
            fig_pres.update_yaxes(tickformat=".0%", range=[0, 1])
            fig_pres.update_layout(**PLOTLY_THEME, height=250)
            st.plotly_chart(fig_pres, use_container_width=True)

            st.markdown('<div class="section-title">Frequência por Disciplina</div>', unsafe_allow_html=True)
            mats_est = matriculas[matriculas["id_estudante"] == est["id_estudante"]]
            freq_est = frequencia[frequencia["id_matricula_disciplina"].isin(mats_est["id_matricula_disciplina"])]
            freq_disc = freq_est.merge(mats_est, on="id_matricula_disciplina").merge(disciplinas, on="id_disciplina")
            freq_disc_agg = freq_disc.groupby("nome").apply(
                lambda x: (x["situacao"] == "PRESENTE").sum() / len(x)
            ).reset_index(name="frequencia")

            fig_disc = px.bar(
                freq_disc_agg, x="nome", y="frequencia",
                color="frequencia",
                color_continuous_scale=["#ff4d4d", "#f5a623", "#22c55e"],
                range_color=[0.5, 1.0],
                labels={"nome": "Disciplina", "frequencia": "Frequência"},
            )
            fig_disc.update_yaxes(tickformat=".0%")
            fig_disc.update_layout(**PLOTLY_THEME, coloraxis_showscale=False, height=300)
            st.plotly_chart(fig_disc, use_container_width=True)
    else:
        st.info("Digite o nome ou matrícula de um estudante para ver sua ficha.")
