import sys
import pandas as pd

SEED = int(sys.argv[1])

pasta = f"../dados/seed_{SEED}"

estudantes   = pd.read_csv(f"{pasta}/estudantes.csv")
matriculas   = pd.read_csv(f"{pasta}/matriculas.csv")
frequencia   = pd.read_csv(f"{pasta}/frequencia.csv")
disciplinas  = pd.read_csv(f"{pasta}/disciplinas.csv")
presenca     = pd.read_csv(f"{pasta}/presenca_campus.csv")
tabela_risco = pd.read_csv(f"{pasta}/tabela_risco_evasao.csv")

sep = lambda titulo: print(f"\n{'─'*45}\n{titulo}\n{'─'*45}")

print(f"\nAnalisando dataset da seed {SEED}\n")


# ESTUDANTES 

sep("ESTUDANTES")

print(f"Total de estudantes: {len(estudantes)}")

print("\nAlunos por cidade (top 10):")
print(estudantes["cidade"].value_counts().head(10).to_string())

print("\nAlunos por curso:")
cursos_ref = {1: "Dev. Sistemas", 2: "Edificações", 3: "Eletrônica",
              4: "Eletrotécnica", 5: "Estradas", 6: "Mecânica", 7: "Química"}
print(estudantes["id_curso"].map(cursos_ref).value_counts().to_string())

print("\nAlunos por ano de ingresso:")
print(estudantes["ano_ingresso"].value_counts().sort_index().to_string())


# RISCO DE EVASÃO

sep("RISCO DE EVASÃO")

dist_risco = tabela_risco["risco_evasao"].value_counts()
total = len(tabela_risco)

print("Distribuição por categoria:")
for categoria, n in dist_risco.items():
    print(f"  {categoria:<12}: {n:>5}  ({n/total:.1%})")

print("\nRisco por cidade (Maceió vs outros):")
tabela_risco["origem"] = tabela_risco["cidade"].apply(
    lambda c: "Maceió" if c == "Maceió" else "Outro município"
)
print(tabela_risco.groupby("origem")["risco_evasao"].value_counts().to_string())


# NOTAS

sep("NOTAS")

print("Média geral por perfil de risco:")
print(tabela_risco.groupby("risco_evasao")["media_geral"].mean().round(2).to_string())

print("\nAcesso, frequência agregada e frequência condicional por perfil:")
print(tabela_risco.groupby("risco_evasao")[["taxa_acesso", "taxa_frequencia", "taxa_frequencia_condicional"]].mean().round(3).to_string())

print("\nDistribuição geral das notas:")
print(tabela_risco["media_geral"].describe().round(2).to_string())


# REPROVAÇÕES HISTÓRICAS

sep("REPROVAÇÕES HISTÓRICAS")

print("Distribuição geral:")
print(tabela_risco["reprovacoes_historicas"].value_counts().sort_index().to_string())

print("\nMédia por perfil de risco:")
print(tabela_risco.groupby("risco_evasao")["reprovacoes_historicas"].mean().round(2).to_string())

alunos_novos  = tabela_risco[tabela_risco["ano_ingresso"] == tabela_risco["ano_ingresso"].max()]
alunos_antigos = tabela_risco[tabela_risco["ano_ingresso"] < tabela_risco["ano_ingresso"].max()]

print(f"\nAlunos ingressantes ({alunos_novos['ano_ingresso'].iloc[0]}): "
      f"{len(alunos_novos)} — reprovações históricas = 0 em todos")
print(f"Alunos veteranos: {len(alunos_antigos)} — "
      f"média de reprovações: {alunos_antigos['reprovacoes_historicas'].mean():.2f}")


# FREQUÊNCIA

sep("FREQUÊNCIA EM SALA")

freq_por_mat = frequencia.groupby("id_matricula_disciplina")["situacao"].apply(
    lambda x: (x == "PRESENTE").sum() / len(x)
).reset_index(name="taxa_presenca")

print(f"Frequência média geral: {freq_por_mat['taxa_presenca'].mean():.1%}")
print(f"Frequência mediana    : {freq_por_mat['taxa_presenca'].median():.1%}")

print("\nFrequência média por perfil de risco:")
freq_por_est = (
    matriculas
    .merge(freq_por_mat, on="id_matricula_disciplina")
    .groupby("id_estudante")["taxa_presenca"]
    .mean()
    .reset_index(name="freq_media")
    .merge(tabela_risco[["id_estudante", "risco_evasao"]], on="id_estudante")
)
print(freq_por_est.groupby("risco_evasao")["freq_media"].mean().round(3).apply(lambda x: f"{x:.1%}").to_string())


# PRESENÇA NO CAMPUS

sep("PRESENÇA NO CAMPUS")

taxa_campus = (presenca["situacao"] == "PRESENTE").mean()
print(f"Taxa geral de presença no campus: {taxa_campus:.1%}")

presenca_est = presenca.groupby("id_estudante")["situacao"].apply(
    lambda x: (x == "PRESENTE").sum() / len(x)
).reset_index(name="taxa_campus")

presenca_est = presenca_est.merge(
    tabela_risco[["id_estudante", "risco_evasao"]], on="id_estudante"
)

print("\nTaxa média de presença no campus por perfil de risco:")
print(presenca_est.groupby("risco_evasao")["taxa_campus"].mean().round(3).apply(lambda x: f"{x:.1%}").to_string())

print("\nTop 10 alunos com menor presença no campus (excluindo desistentes):")
top_ausentes = (
    presenca_est[presenca_est["risco_evasao"] != "DESISTENTE"]
    .merge(estudantes[["id_estudante", "nome"]], on="id_estudante")
    .sort_values("taxa_campus")
    .head(10)[["nome", "risco_evasao", "taxa_campus"]]
)
top_ausentes["taxa_campus"] = top_ausentes["taxa_campus"].apply(lambda x: f"{x:.1%}")
print(top_ausentes.to_string(index=False))


# DISCIPLINAS

sep("DISCIPLINAS")

mat_disc = matriculas.merge(disciplinas, on="id_disciplina")

print("Disciplinas mais cursadas:")
print(mat_disc["nome"].value_counts().head(10).to_string())

print(f"\nMédia de notas por disciplina:")
print(mat_disc.groupby("nome")["media_geral"].mean().round(2).sort_values().to_string())