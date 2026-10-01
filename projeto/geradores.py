import numpy as np
import pandas as pd

from config import *
from utils import gerar_dias_letivos, limpar_nome
from ire import calcular_ire, calcular_ire_agregado, classificar_risco, frequencia_condicional


def gerar_cursos():
    lista = [
        "Desenvolvimento de Sistemas",
        "Edificações",
        "Eletrônica",
        "Eletrotécnica",
        "Estradas",
        "Mecânica",
        "Química",
    ]
    return [{"id_curso": i, "nome_curso": n} for i, n in enumerate(lista, 1)]


def gerar_disciplinas():
    lista = [
        "Português", "Matemática", "História", "Geografia", "Artes",
        "Educação Física", "Química", "Física", "Biologia",
        "Filosofia", "Sociologia", "Inglês", "Espanhol",
    ]
    return [{"id_disciplina": i, "nome": n} for i, n in enumerate(lista, 1)]


def gerar_estudantes(cursos, cidade_bairros):
    """
    Gera o cadastro básico dos estudantes ATIVOS. Nenhum indicador de risco
    é definido aqui -- ele é calculado mais adiante, a partir dos dados
    gerados (ver gerar_tabela_risco).
    """
    cidades = list(cidade_bairros.keys())
    estudantes = []

    for i in range(1, TOTAL_ESTUDANTES + 1):
        ano_ingresso = random.randint(2022, ANO_LETIVO)
        cidade = random.choices(
            cidades,
            weights=[70 if c == "Maceió" else 1 for c in cidades],
            k=1,
        )[0]
        bairro = random.choice(cidade_bairros[cidade])

        estudantes.append({
            "id_estudante": i,
            "matricula": fake.unique.random_number(digits=10),
            "nome": limpar_nome(fake.name()),
            "id_curso": random.choice(cursos)["id_curso"],
            "ano_ingresso": ano_ingresso,
            "situacao": "ATIVO",
            "bairro": bairro,
            "cidade": cidade,
        })

    return estudantes


def gerar_medidas_latentes(estudantes):
    n = len(estudantes)

    grupo_vulneravel = np.random.random(n) < FRACAO_ENGAJAMENTO_BAIXO
    engajamento = np.where(
        grupo_vulneravel,
        np.random.normal(ENGAJAMENTO_BAIXO_MEDIA, ENGAJAMENTO_BAIXO_DESVIO, n),
        np.random.normal(ENGAJAMENTO_OK_MEDIA, ENGAJAMENTO_OK_DESVIO, n),
    )

    ruido_d = np.random.normal(0, DESEMPENHO_RUIDO_DESVIO, n)
    media_bruta = DESEMPENHO_MEDIA_BASE + DESEMPENHO_SENSIBILIDADE_ENG * engajamento + ruido_d
    media_bruta = np.clip(media_bruta, 0, 10)
    di = media_bruta / 10.0

    ruido_a = np.random.normal(0, ACESSO_RUIDO_DESVIO, n)
    ai = ACESSO_MEDIA_BASE + ACESSO_SENSIBILIDADE_ENG * engajamento + ruido_a
    for idx, est in enumerate(estudantes):
        if est["cidade"] != "Maceió":
            lo, hi = ACESSO_PENALIDADE_FORA_MACEIO
            ai[idx] -= np.random.uniform(lo, hi)
    ai = np.clip(ai, 0.30, 1.0)

    ruido_f = np.random.normal(0, FREQ_FATOR_RUIDO_DESVIO, n)
    fator_fi = FREQ_FATOR_MEDIA_BASE + FREQ_FATOR_SENSIBILIDADE_ENG * engajamento + ruido_f
    fator_fi = np.clip(fator_fi, 0.0, 1.0)
    fi = ai * fator_fi

    reprovacoes_historicas = np.round(
        np.clip((1 - di) * REP_HIST_FAIXA_MAX + np.random.normal(0, 0.6, n), 0, REP_HIST_FAIXA_MAX)
    ).astype(int)

    medidas = {}
    for idx, est in enumerate(estudantes):
        medidas[est["id_estudante"]] = {
            "ai_alvo": float(ai[idx]),
            "fi_alvo": float(fi[idx]),
            "di_alvo": float(di[idx]),
            "reprovacoes_historicas": int(reprovacoes_historicas[idx])
            if est["ano_ingresso"] < ANO_LETIVO else 0,
        }
    return medidas


def gerar_matriculas(estudantes, disciplinas, medidas_latentes):
    matriculas = []
    id_md = 1

    for est in estudantes:
        di_alvo = medidas_latentes[est["id_estudante"]]["di_alvo"]
        nota_base = di_alvo * 10.0

        disciplinas_escolhidas = random.sample(disciplinas, DISCIPLINAS_POR_ALUNO)
        for disc in disciplinas_escolhidas:
            nota = np.clip(np.random.normal(nota_base, 0.6), 0, 10)
            matriculas.append({
                "id_matricula_disciplina": id_md,
                "id_estudante": est["id_estudante"],
                "id_disciplina": disc["id_disciplina"],
                "ano_letivo": ANO_LETIVO,
                "media_geral": round(float(nota), 1),
            })
            id_md += 1

    return matriculas


def gerar_presenca_campus(estudantes, medidas_latentes):
    dias_letivos = gerar_dias_letivos()
    registros = []
    id_registro = 1

    for est in estudantes:
        ai_alvo = medidas_latentes[est["id_estudante"]]["ai_alvo"]

        for data in dias_letivos:
            presente_campus = random.random() < ai_alvo
            registros.append({
                "id_registro_campus": id_registro,
                "id_estudante": est["id_estudante"],
                "data": data,
                "situacao": "PRESENTE" if presente_campus else "AUSENTE",
            })
            id_registro += 1

    print(f"[PRESENÇA NO CAMPUS GERADA]\n  Total de registros : {len(registros):>8}\n")
    return registros


def gerar_frequencia(matriculas, estudantes, presenca_campus, medidas_latentes):
    est_por_mat = {m["id_matricula_disciplina"]: m["id_estudante"] for m in matriculas}

    campus_idx = {}
    for r in presenca_campus:
        campus_idx[(r["id_estudante"], r["data"])] = (r["situacao"] == "PRESENTE")

    dias_letivos = gerar_dias_letivos()

    registros = []
    id_registro = 1

    for matricula in matriculas:
        id_est = est_por_mat[matricula["id_matricula_disciplina"]]
        medidas = medidas_latentes[id_est]


        prob_condicional = medidas["fi_alvo"] / medidas["ai_alvo"] if medidas["ai_alvo"] > 0 else 0.0
        prob_condicional = min(prob_condicional, 1.0)

        for data in dias_letivos:
            no_campus = campus_idx.get((id_est, data), False)
            if not no_campus:
                situacao_aula = "FALTA"
            else:
                situacao_aula = "PRESENTE" if random.random() < prob_condicional else "FALTA"

            registros.append({
                "id_registro": id_registro,
                "id_matricula_disciplina": matricula["id_matricula_disciplina"],
                "data_aula": data,
                "situacao": situacao_aula,
            })
            id_registro += 1

    print(f"[FREQUÊNCIA GERADA]\n  Total de registros : {len(registros):>8}\n")
    return registros


def gerar_tabela_risco(estudantes, matriculas, frequencia, presenca_campus, medidas_latentes):
    df_est = pd.DataFrame(estudantes)
    df_mat = pd.DataFrame(matriculas)
    df_freq = pd.DataFrame(frequencia)
    df_campus = pd.DataFrame(presenca_campus)

    agg_campus = df_campus.groupby("id_estudante").agg(
        taxa_acesso=("situacao", lambda x: (x == "PRESENTE").mean())
    ).reset_index()

    df_resumo_aula = df_freq.groupby("id_matricula_disciplina").agg(
        frequencia=("situacao", lambda x: (x == "PRESENTE").mean()),
    ).reset_index()

    df_merged = df_mat.merge(df_resumo_aula, on="id_matricula_disciplina")

    agg_freq = df_merged.groupby("id_estudante").agg(
        taxa_frequencia=("frequencia", "mean"),
        total_disciplinas=("id_disciplina", "count"),
    ).reset_index()

    agg_nota = df_mat.groupby("id_estudante").agg(
        media_geral=("media_geral", "mean"),
    ).reset_index()
    agg_nota["desempenho"] = agg_nota["media_geral"] / 10.0

    df_final = (
        df_est
        .merge(agg_campus, on="id_estudante", how="left")
        .merge(agg_freq, on="id_estudante", how="left")
        .merge(agg_nota, on="id_estudante", how="left")
    )

    reprovacoes_historicas = {
        id_est: medidas_latentes[id_est]["reprovacoes_historicas"] for id_est in medidas_latentes
    }
    df_final["reprovacoes_historicas"] = df_final["id_estudante"].map(reprovacoes_historicas)

    df_final["taxa_acesso"] = df_final["taxa_acesso"].fillna(0).clip(upper=1.0)
    df_final["taxa_frequencia"] = df_final["taxa_frequencia"].fillna(0).clip(upper=1.0)
    df_final["desempenho"] = df_final["desempenho"].fillna(0).clip(upper=1.0)

    df_final["taxa_frequencia_condicional"] = [
        frequencia_condicional(f, a)
        for f, a in zip(df_final["taxa_frequencia"], df_final["taxa_acesso"])
    ]

    df_final["ire"] = df_final.apply(
        lambda r: calcular_ire(
            r["taxa_acesso"],
            r["taxa_frequencia_condicional"],
            r["desempenho"],
        ),
        axis=1,
    )
    df_final["ire_agregado"] = df_final.apply(
        lambda r: calcular_ire_agregado(
            r["taxa_acesso"],
            r["taxa_frequencia"],
            r["desempenho"],
        ),
        axis=1,
    )
    df_final["risco_evasao"] = df_final["ire"].apply(classificar_risco)

    df_final["taxa_acesso"] = df_final["taxa_acesso"].round(4)
    df_final["taxa_frequencia"] = df_final["taxa_frequencia"].round(4)
    df_final["taxa_frequencia_condicional"] = df_final["taxa_frequencia_condicional"].round(4)
    df_final["desempenho"] = df_final["desempenho"].round(4)
    df_final["media_geral"] = df_final["media_geral"].fillna(0).round(1)
    df_final["total_disciplinas"] = df_final["total_disciplinas"].fillna(0).astype(int)

    cols = [
        "id_estudante", "matricula", "nome", "id_curso",
        "ano_ingresso", "bairro", "cidade",
        "taxa_acesso", "taxa_frequencia", "taxa_frequencia_condicional", "desempenho",
        "media_geral", "reprovacoes_historicas", "total_disciplinas",
        "ire", "ire_agregado", "risco_evasao",
    ]
    df_saida = df_final[cols]

    dist = df_saida["risco_evasao"].value_counts(normalize=True).mul(100).round(1)
    media_ire = df_saida["ire"].mean()
    print(
        f"[TABELA DE RISCO — IRE via Equação 2, c=f/a]\n"
        f"{dist.to_string()}\n"
        f"  IRE médio : {media_ire:.1f}\n"
    )

    return df_saida
