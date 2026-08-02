import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.adstock import CHANNELS
from src.roi import ACTIVE_CHANNELS, channel_response


def optimize_budget(coef_map: dict, adstock_cache: dict, gamma_cache: dict, cost_cache: dict,
                     alpha_params: dict,
                     active_channels: list[str] = ACTIVE_CHANNELS,
                     channels: list[str] = CHANNELS,
                     n_restarts: int = 8, seed: int = 42):
    total_budget = sum(cost_cache.values())

    def objective(scales):
        return -sum(channel_response(ch, coef_map, adstock_cache, gamma_cache, alpha_params, s)
                    for ch, s in zip(active_channels, scales))

    def budget_constraint(scales):
        return sum(cost_cache[ch] * s for ch, s in zip(active_channels, scales)) - total_budget

    bounds = [(0, 6) for _ in active_channels]
    cons = {'type': 'eq', 'fun': budget_constraint}
    x0 = np.ones(len(active_channels))

    rng = np.random.default_rng(seed)
    best_res = None
    for trial in range(n_restarts):
        start = x0 if trial == 0 else x0 * (0.7 + 0.6 * rng.random(len(active_channels)))
        res = minimize(objective, start, method='SLSQP', bounds=bounds, constraints=cons,
                        options={'maxiter': 500, 'ftol': 1e-10})
        if res.success and (best_res is None or res.fun < best_res.fun):
            best_res = res

    if best_res is None:
        raise RuntimeError('Otimizador não convergiu em nenhum dos restarts.')

    current_active = sum(channel_response(ch, coef_map, adstock_cache, gamma_cache, alpha_params, 1.0)
                          for ch in active_channels)
    optimized_active = -best_res.fun
    gain_pct = 100 * (optimized_active / current_active - 1)

    rows = []
    for ch, s in zip(active_channels, best_res.x):
        rows.append({
            'canal': ch,
            'budget_atual': cost_cache[ch],
            'budget_otimizado': cost_cache[ch] * s,
            'variacao_%': 100 * (s - 1)
        })
    for ch in channels:
        if ch not in active_channels:
            rows.append({
                'canal': ch,
                'budget_atual': cost_cache[ch],
                'budget_otimizado': 0.0,
                'variacao_%': -100.0 if cost_cache[ch] > 0 else 0.0
            })

    return pd.DataFrame(rows), gain_pct
