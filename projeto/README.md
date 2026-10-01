# Sistema de Prevenção à Evasão

Implementação do IRE com a formulação por frequência condicional `c=f/a`, além dos experimentos de robustez.

## Reprodução completa

Para gerar a população-base, executar os experimentos e produzir automaticamente as figuras:

```bash
python reproduzir_artigo.py
```

Esse comando executa, em sequência:

1. `main.py 42` — população-base e tabela de risco;
2. `analises/analise_analitica.py` — identidade da decomposição, monotonicidade e variância de `c`;
3. `analises/avaliacao_melhorias.py` — experimentos de evasão parcial, FPR fixo, erro de sensor, erro desigual entre grupos, heatmap e suavização;
4. `analises/figuras_melhorias.py` — geração das figuras em PNG e SVG.

## Figuras geradas

A pasta `figuras/` contém:

- `fig_00_evasao_parcial` — cenário central de evasão parcial em estrato de desempenho normal;
- `fig_01_fpr_equivalente` — comparação em taxa de falso alarme de 5%;
- `fig_02_erro_sensor` — efeito de erro de medição de 5% a 25%;
- `fig_03_erro_desigual_grupos` — efeito de taxas de erro diferentes entre grupos;
- `fig_04_heatmap_prevalencia_c` — variação de prevalência e `c` médio;
- `fig_05_suavizacao` — efeito das pseudocontagens sobre `c`;
- `fig_06_distribuicao_risco` — distribuição das faixas do IRE na população-base;
- `fig_07_variancia_condicional` — instabilidade de `c` quando o acesso `a` é baixo.

Cada figura é salva em PNG a 300 dpi e também em SVG para edição vetorial.

## Resultados tabulares

A pasta `resultados_melhorias/` contém os CSVs usados diretamente pelas figuras, incluindo:

- `evasao_parcial.csv` e `evasao_parcial_resumo.csv`;
- `taxas_equivalentes.csv` e `taxas_equivalentes_intervalos.csv`;
- `erro_sensor.csv` e `erro_sensor_intervalos.csv`;
- `bias_grupos.csv`;
- `heatmap_prevalencia_c.csv` e `heatmap_prevalencia_c_resumo.csv`;
- `suavizacao_pseudocontagens.csv`.

