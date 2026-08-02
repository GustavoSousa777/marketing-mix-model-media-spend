import numpy as np
import pandas as pd

CHANNELS = [
    'Paid_Views', 'Organic_Views', 'Google_Impressions',
    'Email_Impressions', 'Facebook_Impressions', 'Affiliate_Impressions'
]

COLORS = ['#2c7bb6', '#1a9641', '#d7191c', '#fdae61', '#762a83', '#e66101']

DECAY_GRID = np.arange(0.1, 1.0, 0.1)
ALPHA_GRID = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])


def geometric_adstock(x: np.ndarray, decay: float) -> np.ndarray:
    assert 0 <= decay <= 1
    result = np.zeros_like(x, dtype=float)
    result[0] = x[0]
    for t in range(1, len(x)):
        result[t] = x[t] + decay * result[t - 1]
    return result


def hill_saturation(x: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    assert alpha > 0 and gamma > 0
    return x**alpha / (x**alpha + gamma**alpha)


def select_decay_alpha(df, channels: list[str] = CHANNELS, sales_col: str = 'Sales',
                        decays: np.ndarray = DECAY_GRID, alphas: np.ndarray = ALPHA_GRID):
    decay_params, alpha_params, gamma_params = {}, {}, {}
    rows = []
    for ch in channels:
        best_corr, best_abs_corr, best_decay, best_alpha = 0.0, -1.0, decays[0], alphas[0]
        for d in decays:
            ads = geometric_adstock(df[ch].values, d)
            gamma = ads.mean()
            for a in alphas:
                sat = hill_saturation(ads, a, gamma)
                c = pd.Series(sat).corr(df[sales_col])
                if abs(c) > best_abs_corr:
                    best_corr, best_abs_corr, best_decay, best_alpha = c, abs(c), d, a
        decay_params[ch] = best_decay
        alpha_params[ch] = best_alpha
        gamma_params[ch] = geometric_adstock(df[ch].values, best_decay).mean()
        rows.append({
            'canal': ch,
            'melhor_decay': best_decay,
            'melhor_alpha': best_alpha,
            'corr_sat': round(best_corr, 3)
        })
    return decay_params, alpha_params, gamma_params, pd.DataFrame(rows)


def transform_channel(x: np.ndarray, decay: float, alpha: float, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    ads = geometric_adstock(x, decay)
    sat = hill_saturation(ads, alpha, gamma)
    return ads, sat


def transform_all_channels(df, decay_params: dict, alpha_params: dict, gamma_params: dict,
                            channels: list[str] = CHANNELS):
    df_t = df.copy()
    for ch in channels:
        ads, sat = transform_channel(df[ch].values, decay_params[ch], alpha_params[ch], gamma_params[ch])
        df_t[f'{ch}_adstock'] = ads
        df_t[f'{ch}_sat'] = sat
    return df_t
