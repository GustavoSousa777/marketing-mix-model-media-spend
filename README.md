# Marketing Mix Model — Divisão A

Modelo de Marketing Mix (MMM) para estimar a contribuição incremental de cada canal de mídia em vendas, calcular ROI por canal e recomendar redistribuição de budget — construído sobre o dataset público [Sample Media Spend Data](https://www.kaggle.com/datasets/gsagar12/dspp1) (Kaggle).

## Objetivo

Responder três perguntas de negócio:

1. Qual parcela das vendas é explicada por cada canal de mídia, isolando sazonalidade?
2. Canais que consomem mais volume de investimento são os que mais retornam em vendas?
3. Dado o mesmo budget total, existe uma redistribuição entre canais que aumenta vendas?

## Estrutura do repositório

```
mmm-portfolio/
├── data/
│   ├── raw/              # dataset original (Kaggle), não versionado
│   └── processed/        # dados limpos e artefatos gerados pelos notebooks
├── notebooks/
│   ├── 01_eda.ipynb              # exploração e limpeza
│   ├── 02_transformations.ipynb  # adstock e saturação (conceitual)
│   ├── 03_modeling.ipynb         # seleção de parâmetros, NNLS, diagnóstico, bootstrap
│   └── 04_roi_optimizer.ipynb    # ROI por canal e otimização de budget
├── src/
│   ├── adstock.py         # adstock geométrico, saturação (Hill), grid search de parâmetros
│   ├── roi.py              # cálculo de ROI e decomposição de vendas
│   └── optimizer.py        # otimizador de realocação de budget (SLSQP)
├── app/
│   └── dashboard.py       # dashboard interativo (Streamlit)
├── outputs/figures/       # gráficos gerados pelos notebooks
├── requirements.txt
└── README.md
```

## Metodologia

**Adstock + saturação.** Cada canal passa por adstock geométrico (efeito residual da mídia ao longo das semanas) seguido de saturação Hill (retorno marginal decrescente). Os três parâmetros de cada transformação (`decay`, `alpha`, `gamma`) são escolhidos por grid search maximizando a correlação com `Sales` — usando **apenas as 93 semanas de treino**. Os parâmetros escolhidos são então aplicados ao dataset completo (`03_modeling.ipynb`), para que a etapa de seleção de hiperparâmetro nunca veja as 20 semanas reservadas como teste.

**Modelagem.** Testei Ridge com `positive=True` primeiro; a validação cruzada mostrou R² próximo de zero com 93 semanas de treino, então o modelo final é NNLS (Non-Negative Least Squares) sobre os canais saturados + sazonalidade (`sin`/`cos` deslocados), sem intercepto separado. Coeficientes ≥ 0 por restrição do método — decisão deliberada, dado que investimento em mídia não deveria ter efeito negativo em vendas num MMM.

**Diagnóstico e incerteza.** Além de R²/MAPE/RMSE em treino e teste, o notebook inclui:
- Estatística de Durbin-Watson e plot de resíduo ao longo do tempo, para checar autocorrelação não capturada pela sazonalidade.
- Intervalo de confiança dos coeficientes via block bootstrap (blocos de 6 semanas, preservando a estrutura temporal da série — resample i.i.d. subestimaria a variância dado resíduos autocorrelacionados).

**ROI e otimização.** `src/roi.py` converte contribuição em vendas por canal em ROI, usando CPMs ilustrativos (o dataset não traz custo real em R$, só impressões/views — deixado explícito no dashboard). `src/optimizer.py` usa SLSQP com múltiplos restarts para redistribuir o budget total entre os canais com efeito comprovado, maximizando vendas projetadas.

## Principais resultados

| Métrica | Treino | Teste | Dataset completo |
|---|---|---|---|
| R² | 0.51 | 0.26 | 0.56 |
| MAPE | 25% | 28% | 31% |

- Apenas **Google, Facebook e Email** sobrevivem com coeficiente positivo no NNLS; Paid Views, Organic Views e Affiliate não têm efeito incremental comprovado.
- Facebook consome 15% do volume investido mas responde por ~37% da contribuição em vendas do modelo — Google consome 46% do volume e contribui ~39%; Email consome 37% do volume e contribui menos de 1%.
- ROI estimado (custo ilustrativo): Facebook 40.4x, Google 10.3x, Email 1.1x no ponto central — mas com intervalos de confiança largos (bootstrap), especialmente para Facebook e Email, que devem ser lidos como direcionais, não exatos.
- O otimizador de budget projeta um ganho de +19.9% em vendas mantendo o mesmo total investido, reduzindo Email e realocando para Facebook.

## Limitações conhecidas

- **Amostra pequena para holdout único** (113 semanas, 20 de teste): um único split cronológico está sujeito a variância alta; validação em janela deslizante (walk-forward CV) exigiria repensar o trade-off treino/teste dado o tamanho atual dos dados.
- **ROI depende de custo assumido, não real**: o dataset não traz gasto em R$ por canal. A curva de saturação e o ranking relativo de eficiência são a parte robusta; o valor absoluto de ROI em reais não é.
- **Coeficientes com incerteza relevante**: o bootstrap mostra que o efeito de Facebook e Email tem intervalo de confiança próximo de zero — a recomendação de budget deve ser tratada como hipótese a testar (ex. teste incremental), não como certeza.
- **Sem modelo baseline**: não há comparação contra um modelo ingênuo (ex. só sazonalidade, sem mídia) para isolar quanto do R² vem de fato dos canais.
- **Seleção de decay/alpha/gamma por correlação simples**, não pelo R² final do NNLS — proxy rápida e razoável, mas uma busca conjunta seria mais rigorosa.

## Como rodar

```bash
pip install -r requirements.txt
```

1. Baixe o dataset (Kaggle *Sample Media Spend Data*) e salve em `data/raw/`.
2. Rode os notebooks em ordem: `01_eda.ipynb` → `02_transformations.ipynb` → `03_modeling.ipynb` → `04_roi_optimizer.ipynb`. Cada um lê o output do anterior em `data/processed/`.
3. Dashboard interativo:

```bash
streamlit run app/dashboard.py
```

## Stack

Python, pandas, numpy, scipy (NNLS, SLSQP, otimização), scikit-learn (Ridge, métricas), matplotlib/seaborn (notebooks), Streamlit + Plotly (dashboard).
