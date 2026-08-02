import numpy as np
import pandas as pd

from src.adstock import CHANNELS, geometric_adstock, hill_saturation

ACTIVE_CHANNELS = ['Google_Impressions', 'Email_Impressions', 'Facebook_Impressions']

COST_PER_1000 = {
    'Paid_Views': 15.0,
    'Organic_Views': 0.0,
    'Google_Impressions': 8.0,
    'Email_Impressions': 2.0,
    'Facebook_Impressions': 6.0,
    'Affiliate_Impressions': 20.0
}


def build_response_caches(df, decay_params: dict, gamma_params: dict, channels: list[str] = CHANNELS):
    adstock_cache, gamma_cache, cost_cache = {}, {}, {}
    for ch in channels:
        ads = geometric_adstock(df[ch].values, decay_params[ch])
        adstock_cache[ch] = ads
        gamma_cache[ch] = gamma_params[ch]
        cost_cache[ch] = df[ch].values.sum() / 1000.0 * COST_PER_1000[ch]
    return adstock_cache, gamma_cache, cost_cache


def channel_response(ch: str, coef_map: dict, adstock_cache: dict, gamma_cache: dict,
                      alpha_params: dict, scale: float = 1.0) -> float:
    ads_scaled = adstock_cache[ch] * scale
    sat = hill_saturation(ads_scaled, alpha_params[ch], gamma_cache[ch])
    return coef_map.get(f'{ch}_sat', 0.0) * sat.sum()


def compute_roi_table(coef_map: dict, adstock_cache: dict, gamma_cache: dict,
                       cost_cache: dict, alpha_params: dict,
                       channels: list[str] = CHANNELS) -> pd.DataFrame:
    rows = []
    for ch in channels:
        contrib = channel_response(ch, coef_map, adstock_cache, gamma_cache, alpha_params, 1.0)
        cost = cost_cache[ch]
        roi = contrib / cost if cost > 0 else np.nan
        rows.append({'canal': ch, 'custo_assumido': cost, 'contribuicao_vendas': contrib, 'roi': roi})
    return pd.DataFrame(rows).sort_values('roi', ascending=False, na_position='last')


def decompose_sales(df, coef_map: dict, channels: list[str] = CHANNELS) -> pd.DataFrame:
    base = (
        coef_map.get('sin_season_shift', 0.0) * (df['sin_season'].values + 1)
        + coef_map.get('cos_season_shift', 0.0) * (df['cos_season'].values + 1)
    )
    decomposition = pd.DataFrame({'Calendar_Week': df['Calendar_Week'], 'Sales': df['Sales'], 'Base': base})
    for ch in channels:
        decomposition[f'{ch}_contrib'] = coef_map.get(f'{ch}_sat', 0.0) * df[f'{ch}_sat'].values
    decomposition['Sales_pred'] = decomposition['Base'] + decomposition[[f'{ch}_contrib' for ch in channels]].sum(axis=1)
    return decomposition
