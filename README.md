# Sistema de Prevenção à Evasão

Código do artigo "Quando o acesso ao campus melhora um índice de risco de evasão? Um mapa de condições por simulação".

O projeto compara formas de incorporar o acesso físico ao campus a um índice de risco de evasão (IRE), com pesos fixos e com pesos ajustados por regressão logística. Todos os dados são simulados. O estudo não valida um modelo preditivo.

## Reprodução completa

Requer Python 3.12.3 e as bibliotecas de `projeto/requirements.txt`. A partir da raiz do repositório:

```bash
cd projeto
python reproduzir_artigo.py
```

O comando leva alguns minutos e executa, em sequência (só as etapas 6 e 7 usam mais de um núcleo, até quatro):

1. `main.py 42`: população-base (5.000 estudantes, gravada em `dados/seed_42/`);
2. `analises/analise_analitica.py`: identidade da ausência, derivadas do IRE e variância de `c`;
3. `analises/sensibilidade_pesos.py`: caracterização da população, pesos, limiares e estabilidade entre sementes;
4. `analises/avaliacao_melhorias.py`: comparação a FPR fixo, erro de sensor, grupos e suavização;
5. `analises/mapa_condicoes.py`: grade de 112 cenários com 20 sementes;
6. `analises/sensibilidade_desempenho.py`: repetição da grade com desempenho mais discriminativo;
7. `analises/erro_sensor_grade.py`: repetição da grade com erro de sensor;
8. `analises/figuras_melhorias.py`: figuras em PNG (300 dpi) e SVG.

## Escores comparados

`a` é a taxa de acesso, `f` a frequência agregada, `c = f/a` a frequência condicional e `d` o desempenho.

| Sigla | Escore | Pesos fixos |
|---|---|---|
| F0 | `wf(1-f) + wd(1-d)` (sem acesso) | 0,50; 0,50 |
| F1 (IRE) | `wa(1-a) + wc(1-c) + wd(1-d)` | 0,30; 0,35; 0,35 |
| F2 | `wa(1-a) + wf(1-f) + wd(1-d)` | 0,30; 0,35; 0,35 |
| F3 | `w1(1-a) + w2(a-f) + wd(1-d)` | 0,30; 0,35; 0,35 |
| F0b | `0,5(1-c) + 0,5(1-d)` (usa acesso indiretamente) | 0,50; 0,50 |

## Módulos (em `projeto/`)

- `ire.py`: IRE de 0 a 100, frequência condicional e faixas de risco;
- `formulacoes.py`: escores F0 a F3 e F0b, com pesos fixos ou ajustados;
- `metricas.py`: AUC, Spearman, calibração de limiar e taxas;
- `geradores.py`: população-base;
- `gerador_grade.py`: gerador da grade de condições;
- `gerador_mecanistico.py`: gerador com estado latente.

## Sementes

- População-base: 42, com 1, 7, 123 e 2024 na verificação de estabilidade;
- Grade de condições: 1000 a 1019;
- Gerador mecanístico: 1, 7, 42, 123 e 2024.

## Correspondência com o artigo

Os arquivos ficam em `projeto/resultados_melhorias/` e `projeto/figuras/`.

| Artigo | Arquivo |
|---|---|
| Tabela 3 | parâmetros em `gerador_mecanistico.py` |
| Tabela 4 | `populacao_base_faixas.csv` |
| Tabela 5 e correlações (4.1) | `populacao_base_descritivas.csv`, `populacao_base_correlacoes.csv` |
| Comparação com IREf (4.1) | `populacao_base_comparacao.csv` |
| Estabilidade entre sementes (4.1) | `estabilidade_sementes.csv` |
| Tabela 6 | `sensibilidade_pesos.csv`, `sensibilidade_pesos_grade.csv` |
| Tabela 7 e comparação com F0b (4.5) | `formulacoes_regimes.csv` |
| Figura 1 | `formulacoes_mapa.csv`, `fig_04_mapa_condicoes` |
| Efeitos por sinal de Δa (4.3) | `formulacoes_sinal_delta_a.csv` |
| Tabela 8 | `coeficiente_acesso.csv` |
| Limites de ΔAUC (4.3) | `sensibilidade_limite_auc.csv` |
| Controle do FPR (4.3) | `controle_fpr.csv` |
| Prevalência (4.3) | `prevalencia.csv` |
| Poder discriminativo do desempenho (4.3) | `sensibilidade_desempenho.csv` |
| Equivalência entre formulações (4.4) | `equivalencia_f2_f3.csv`, `equivalencia_f1_f2.csv` |
| Tabela 9 | `taxas_equivalentes.csv`, `fig_01_fpr_equivalente` |
| Erro de medição e reconciliação (4.7) | `erro_sensor.csv`, `fig_02_erro_sensor` |
| Erro de sensor na grade (4.7) | `erro_sensor_grade.csv` |
| Dois grupos com erro desigual (3.8) | `bias_grupos.csv`, `fig_03_erro_desigual_grupos` |
| Suavização (4.7) | `suavizacao_resumo.csv`, `suavizacao_pseudocontagens.csv`, `fig_05_suavizacao` |
| Tabela 10 | `variancia_condicional.csv`, `fig_07_variancia_condicional` |

`formulacoes_replicas.csv` traz as métricas de cada réplica da grade. `fig_06_distribuicao_risco` mostra as faixas da Tabela 4.

## Painel

```bash
cd projeto/analises
streamlit run dashboard.py
```

## Reconhecimento facial

O módulo `reconhecimento_facial/` não foi usado nos experimentos e é distribuído sem nenhuma imagem.
