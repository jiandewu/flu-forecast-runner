"""ED bridge for FluSight hospital admissions (used by automation/flusight_ed.py when the config sets "ed_bridge").

Bridge forecast of a location: the ED quantiles from the MetroCast run's file (proportions, the ones submitted for the ED
target) times r, the geometric mean of admissions / ED over the last `weeks` weeks of the FluSight
data (both positive). The admissions forecast becomes a blend of the model's quantiles and the
bridge's, with the bridge's weight per horizon 0-3:
    "quantile": weighted average of the quantiles (sorted);
    "pool":     linear pool (mixture) of the two distributions (pooled_hyb.linear_pool).
Only locations whose ED rows were replaced from that file are bridged; the others, and every location in a
week without the file, keep the model's admissions forecast unchanged.

Config (config/flusight/pooled_hyb.json, optional):
    "ed_bridge": {"weight": [w0, w1, w2, w3], "weeks": 2, "method": "quantile",
                  "decline": {"locations": ["US"], "growth": -0.05, "weight": [w0, w1, w2, w3]}}
"decline" (optional): for the listed locations whose admissions fell over the last 3 weeks faster than
"growth" (trailing growth = (z[t] - z[t-3]) / 3, z = log1p(value * scale), data through the forecast's
last week), the bridge gets the "decline" weights instead; absent: the same weight everywhere.
"""
import numpy as np

METHODS = ('quantile', 'pool')


def check_config(cfg, horizons):
    w = np.asarray(cfg['weight'], dtype=float)
    if w.shape != (horizons,) or (w < 0).any() or (w > 1).any():
        raise ValueError(f'ed_bridge weight needs {horizons} values in [0, 1], got {cfg["weight"]}')
    if cfg.get('method', 'quantile') not in METHODS:
        raise ValueError(f'ed_bridge method must be one of {METHODS}')
    if int(cfg.get('weeks', 2)) < 1:
        raise ValueError('ed_bridge weeks must be >= 1')
    return w, int(cfg.get('weeks', 2)), cfg.get('method', 'quantile')


def check_decline(cfg, horizons):
    """(locations, growth threshold, weights) of the config's "decline", or None."""
    d = cfg.get('decline')
    if not d:
        return None
    w = np.asarray(d['weight'], dtype=float)
    if w.shape != (horizons,) or (w < 0).any() or (w > 1).any():
        raise ValueError(f'ed_bridge decline weight needs {horizons} values in [0, 1], got {d["weight"]}')
    locations = d['locations']
    if not isinstance(locations, list) or not locations:
        raise ValueError('ed_bridge decline locations must be a non-empty list')
    growth = float(d['growth'])
    if growth >= 0:
        raise ValueError('ed_bridge decline growth must be negative')
    return [str(x) for x in locations], growth, w


def trailing_growth(z, last):
    """(z[last] - z[last - 3 weeks]) / 3 per location from a date x location frame of z (NaN when a week is missing)."""
    weeks = [last - np.timedelta64(7 * k, 'D') for k in (0, 3)]
    if any(w not in z.index for w in weeks):
        return z.iloc[0] * np.nan
    return (z.loc[weeks[0]] - z.loc[weeks[1]]) / 3


def ratio(hosp, ed, weeks):
    """Admissions / ED per location: geometric mean over the last `weeks` rows of two date x location
    frames ending at the same date (NaN where no week has both positive)."""
    h = hosp.iloc[-weeks:]
    e = ed.reindex(index=h.index, columns=h.columns)
    with np.errstate(divide='ignore', invalid='ignore'):
        lr = np.log(h.where(h > 0) / e.where(e > 0))
    return np.exp(lr.mean(axis=0, skipna=True))


def blend(model, bridge, weights, method='quantile', taus=None):
    """model, bridge: quantiles (N, H, Q); weights: bridge weight per horizon (H,) -> blended (N, H, Q)."""
    model = np.asarray(model, dtype=float)
    bridge = np.asarray(bridge, dtype=float)
    out = np.empty_like(model)
    for h, w in enumerate(weights):
        if method == 'quantile':
            out[:, h] = (1 - w) * model[:, h] + w * bridge[:, h]
        elif method == 'pool':
            from dmaprime.models.pooled_hyb import linear_pool  # torch only when needed
            out[:, h] = linear_pool(model[:, h], bridge[:, h], np.asarray(taus, dtype=float), w=w)
        else:
            raise ValueError(f'unknown method {method}')
    return np.sort(out, axis=2)
