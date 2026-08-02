import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_percentage_error, r2_score

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.adstock import CHANNELS, COLORS
from src.optimizer import optimize_budget
from src.roi import ACTIVE_CHANNELS, build_response_caches, channel_response, compute_roi_table

CHANNEL_COLOR = dict(zip(CHANNELS, COLORS))
DATA_DIR = ROOT_DIR / 'data' / 'processed'

st.set_page_config(page_title='MMM — Divisão A', layout='wide')


@st.cache_data
def load_data():
    div = pd.read_csv(DATA_DIR / 'division_a_clean.csv')

    decomposition = pd.read_csv(DATA_DIR / 'division_a_decomposition.csv')
    decomposition['Calendar_Week'] = pd.to_datetime(decomposition['Calendar_Week'])

    coef_table = pd.read_csv(DATA_DIR / 'division_a_model_coefficients.csv')
    coef_map = dict(zip(coef_table['feature'], coef_table['coeficiente']))

    params_table = pd.read_csv(DATA_DIR / 'division_a_selected_params.csv')
    decay_params = dict(zip(params_table['canal'], params_table['decay']))
    alpha_params = dict(zip(params_table['canal'], params_table['alpha']))
    gamma_params = dict(zip(params_table['canal'], params_table['gamma']))

    return div, decomposition, coef_map, decay_params, alpha_params, gamma_params


div, decomposition, coef_map, decay_params, alpha_params, gamma_params = load_data()
adstock_cache, gamma_cache, cost_cache = build_response_caches(div, decay_params, gamma_params)
df_roi = compute_roi_table(coef_map, adstock_cache, gamma_cache, cost_cache, alpha_params)

total_sales = decomposition['Sales'].sum()
r2_model = r2_score(decomposition['Sales'], decomposition['Sales_pred'])
mape_model = mean_absolute_percentage_error(decomposition['Sales'], decomposition['Sales_pred'])
total_budget = sum(cost_cache.values())

volume_share = (div[CHANNELS].sum() / div[CHANNELS].sum().sum() * 100)
channel_contrib_cols = [f'{ch}_contrib' for ch in CHANNELS]
contrib_totals = decomposition[channel_contrib_cols].sum()
contrib_share = contrib_totals / decomposition['Sales_pred'].sum() * 100


st.title('Marketing Mix Model — Divisão A')
st.caption(
    'Pipeline completo: EDA → Adstock/Saturação → Modelagem (NNLS, coeficientes não-negativos) '
    '→ ROI e Otimização de Budget. Todos os números abaixo vêm dos notebooks 01–04 deste repositório.'
)

with st.expander('⚠️ Sobre os custos usados no ROI e no otimizador'):
    st.markdown(
        "O dataset original (Kaggle *Sample Media Spend Data*) só traz impressões/views por canal, "
        "**não traz custo real em R$**. O ROI e a recomendação de budget abaixo usam CPMs "
        "ilustrativos (definidos em `src/roi.py`), claramente marcados como suposição, não como "
        "gasto real desta divisão. A metodologia (curva de saturação + otimizador) continua válida "
        "com dados reais de custo — só o dicionário de custo muda.\n\n"
        "No simulador da aba 'Otimizador de Budget', o slider re-escala o custo de cada canal, mas "
        "o ponto de inflexão da curva de saturação (`gamma`) permanece fixo no valor histórico — a "
        "curva em si não se re-normaliza para o novo total de budget. É uma simplificação aceitável "
        "para variações moderadas, mas fica menos precisa quanto mais o budget simulado se afasta "
        "do budget histórico."
    )

col1, col2, col3, col4 = st.columns(4)
col1.metric('Vendas no período', f'R$ {total_sales/1e6:.1f}M')
col2.metric('R² do modelo', f'{r2_model:.2f}')
col3.metric('MAPE do modelo', f'{mape_model*100:.0f}%')
col4.metric('Budget total assumido', f'R$ {total_budget/1e3:.0f}k')

st.divider()

tab_vendas, tab_canais, tab_roi, tab_otimizador = st.tabs([
    '📈 Vendas e Decomposição', '📊 Canais', '💰 ROI', '🎯 Otimizador de Budget'
])

with tab_vendas:
    st.subheader('Vendas reais vs. previstas pelo modelo')
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=decomposition['Calendar_Week'], y=decomposition['Sales'],
                              name='Vendas reais', line=dict(color='#333333', width=2)))
    fig.add_trace(go.Scatter(x=decomposition['Calendar_Week'], y=decomposition['Sales_pred'],
                              name='Previsto pelo modelo', line=dict(color='#2c7bb6', width=2, dash='dash')))
    fig.update_layout(height=400, margin=dict(t=20, b=20), yaxis_title='Vendas', legend=dict(orientation='h'))
    st.plotly_chart(fig, width='stretch')
    st.caption(
        f'O modelo explica {r2_model*100:.0f}% da variação semanal de vendas (R² = {r2_model:.2f}) '
        f'com um erro médio de {mape_model*100:.0f}% (MAPE) — ajuste razoável para 113 semanas com '
        'picos sazonais fortes, não um encaixe perfeito. Isso está documentado na Fase 3.'
    )

    st.subheader('Decomposição: base + contribuição por canal')
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=decomposition['Calendar_Week'], y=decomposition['Base'],
        name='Base + sazonalidade', stackgroup='one', line=dict(color='#bdbdbd')
    ))
    for ch in CHANNELS:
        fig2.add_trace(go.Scatter(
            x=decomposition['Calendar_Week'], y=decomposition[f'{ch}_contrib'],
            name=ch.replace('_', ' '), stackgroup='one', line=dict(color=CHANNEL_COLOR[ch])
        ))
    fig2.update_layout(height=420, margin=dict(t=20, b=20), yaxis_title='Vendas', legend=dict(orientation='h'))
    st.plotly_chart(fig2, width='stretch')

with tab_canais:
    st.subheader('Volume investido vs. contribuição real em vendas')
    st.caption(
        'O ponto central da Fase 3: canais com mais volume não são necessariamente os que mais '
        'vendem. Compare as duas barras de cada canal.'
    )

    compare_df = pd.DataFrame({
        'canal': [ch.replace('_', ' ') for ch in CHANNELS],
        '% do volume investido': [volume_share[ch] for ch in CHANNELS],
        '% da contribuição em vendas': [contrib_share.get(f'{ch}_contrib', 0.0) for ch in CHANNELS],
    })

    fig3 = go.Figure()
    fig3.add_trace(go.Bar(x=compare_df['canal'], y=compare_df['% do volume investido'],
                           name='% do volume investido', marker_color='#9ecae1'))
    fig3.add_trace(go.Bar(x=compare_df['canal'], y=compare_df['% da contribuição em vendas'],
                           name='% da contribuição em vendas', marker_color='#2c7bb6'))
    fig3.update_layout(barmode='group', height=420, margin=dict(t=20, b=20), yaxis_title='%')
    st.plotly_chart(fig3, width='stretch')

    maior_gap = (compare_df['% do volume investido'] - compare_df['% da contribuição em vendas']).idxmax()
    menor_gap = (compare_df['% da contribuição em vendas'] - compare_df['% do volume investido']).idxmax()
    st.info(
        f"**{compare_df.loc[maior_gap, 'canal']}** consome {compare_df.loc[maior_gap, '% do volume investido']:.1f}% "
        f"do volume mas entrega só {compare_df.loc[maior_gap, '% da contribuição em vendas']:.1f}% das vendas — "
        "o maior desperdício relativo do mix.\n\n"
        f"**{compare_df.loc[menor_gap, 'canal']}** faz o oposto: {compare_df.loc[menor_gap, '% do volume investido']:.1f}% "
        f"do volume entregando {compare_df.loc[menor_gap, '% da contribuição em vendas']:.1f}% das vendas — "
        "o canal mais eficiente do mix."
    )

    st.subheader('Coeficientes do modelo por canal')
    coef_df = pd.DataFrame({
        'canal': CHANNELS,
        'canal_label': [ch.replace('_', ' ') for ch in CHANNELS],
        'coeficiente': [coef_map.get(f'{ch}_sat', 0.0) for ch in CHANNELS]
    }).sort_values('coeficiente')
    fig4 = go.Figure(go.Bar(
        x=coef_df['coeficiente'], y=coef_df['canal_label'], orientation='h',
        marker_color=[CHANNEL_COLOR[ch] for ch in coef_df['canal']]
    ))
    fig4.update_layout(height=350, margin=dict(t=20, b=20), xaxis_title='Contribuição marginal em Sales')
    st.plotly_chart(fig4, width='stretch')
    zero_channels = [ch.replace('_', ' ') for ch in CHANNELS if coef_map.get(f'{ch}_sat', 0.0) == 0.0]
    if zero_channels:
        st.caption(
            f"Canais com coeficiente zero ({', '.join(zero_channels)}): o modelo (Fase 3) não encontrou "
            "efeito incremental comprovado em vendas para eles, com a restrição de não-negatividade do NNLS."
        )

with tab_roi:
    st.subheader('ROI por canal (custo ilustrativo)')
    roi_plot_df = df_roi.dropna(subset=['roi']).sort_values('roi')
    fig5 = go.Figure(go.Bar(
        x=roi_plot_df['roi'], y=[c.replace('_', ' ') for c in roi_plot_df['canal']], orientation='h',
        marker_color=[CHANNEL_COLOR[c] for c in roi_plot_df['canal']],
        text=[f'{v:.1f}x' for v in roi_plot_df['roi']], textposition='outside'
    ))
    fig5.update_layout(height=350, margin=dict(t=20, b=20), xaxis_title='ROI (vendas geradas / custo assumido)')
    st.plotly_chart(fig5, width='stretch')

    roi_active_df = df_roi[df_roi['roi'] > 0].sort_values('roi', ascending=False)
    best_roi_ch = roi_active_df.iloc[0]
    worst_roi_ch = roi_active_df.iloc[-1]
    st.success(
        f"**{best_roi_ch['canal'].replace('_', ' ')}** tem o melhor ROI sob os custos assumidos "
        f"({best_roi_ch['roi']:.1f}x) — {best_roi_ch['roi']/worst_roi_ch['roi']:.1f}x o retorno de "
        f"**{worst_roi_ch['canal'].replace('_', ' ')}** ({worst_roi_ch['roi']:.1f}x), o pior ROI entre "
        "os canais com efeito comprovado em vendas."
    )

    st.dataframe(
        df_roi.assign(
            canal=lambda d: d['canal'].str.replace('_', ' '),
            custo_assumido=lambda d: d['custo_assumido'].round(0),
            contribuicao_vendas=lambda d: d['contribuicao_vendas'].round(0),
            roi=lambda d: d['roi'].round(2),
        ),
        width='stretch', hide_index=True
    )

with tab_otimizador:
    st.subheader('Simulador: e se o budget total mudar?')
    st.caption(
        'Ajuste o budget total abaixo e o otimizador (o mesmo de `src/optimizer.py`, usado na Fase 4) '
        'recalcula a alocação entre Google, Facebook e Email que maximiza vendas — respeitando as '
        'mesmas curvas de saturação calibradas na Fase 2. Nenhum coeficiente é reestimado aqui, só a '
        'alocação é re-otimizada.'
    )

    budget_pct = st.slider('Budget total (% do atual)', min_value=50, max_value=150, value=100, step=5)
    scaled_cost_cache = {ch: cost * (budget_pct / 100) for ch, cost in cost_cache.items()}

    df_realloc, gain_pct = optimize_budget(coef_map, adstock_cache, gamma_cache, scaled_cost_cache, alpha_params)

    col_a, col_b = st.columns(2)
    col_a.metric('Budget simulado', f"R$ {sum(scaled_cost_cache.values())/1e3:.0f}k",
                 delta=f'{budget_pct - 100:+d}% vs. atual')
    col_b.metric('Ganho projetado vs. manter a alocação atual', f'{gain_pct:+.1f}%')

    fig6 = go.Figure()
    fig6.add_trace(go.Bar(x=[c.replace('_', ' ') for c in df_realloc['canal']],
                          y=df_realloc['budget_atual'] * (budget_pct / 100),
                          name='Se mantivesse a alocação atual', marker_color='#9ecae1'))
    fig6.add_trace(go.Bar(x=[c.replace('_', ' ') for c in df_realloc['canal']],
                          y=df_realloc['budget_otimizado'],
                          name='Alocação recomendada', marker_color='#2c7bb6'))
    fig6.update_layout(barmode='group', height=400, margin=dict(t=20, b=20), yaxis_title='Budget (R$)')
    st.plotly_chart(fig6, width='stretch')

    st.subheader('Curva de resposta — onde cada canal ativo está na sua curva de saturação')
    scale_range = np.linspace(0.1, 2.5, 60)
    fig7 = go.Figure()
    for ch in ACTIVE_CHANNELS:
        responses = [channel_response(ch, coef_map, adstock_cache, gamma_cache, alpha_params, s) for s in scale_range]
        fig7.add_trace(go.Scatter(x=scale_range, y=responses, name=ch.replace('_', ' '),
                                  line=dict(color=CHANNEL_COLOR[ch])))
    fig7.update_layout(
        height=400, margin=dict(t=20, b=20),
        xaxis_title='Escala do investimento atual (1.0 = investimento de hoje)',
        yaxis_title='Contribuição total em vendas'
    )
    st.plotly_chart(fig7, width='stretch')
    st.caption(
        'Curvas mais achatadas (ex.: Google, perto do topo) indicam retorno marginal decrescente — '
        'investir mais ali rende cada vez menos. É essa inclinação, não o ROI médio isolado, que o '
        'otimizador usa para decidir a realocação.'
    )
