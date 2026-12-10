"""FluSight ED forecast from DMAPRIME-ObsHYB (used by automation/auto_submit.py).

The weekly MetroCast run (automation/metrocast_weekly.py combine) writes flusight_ed.csv to its run
record (branch runs-metrocast, or runs-metrocast-shadow for shadow runs): quantiles of the % ED visits for influenza (as proportions)
for the nation and every state's NSSP series, from the networks trained for MetroCast.

The FluSight weekly run replaces the ED rows of the HYB file with them, location by location
(hub.submission_frame, as for HYB's own rows). A location keeps HYB's forecast when the file has
no forecast for it from the same week, or its last observed value differs from FluSight's data.
A location HYB has no ED forecast for because its data stop a week early (no value for the last week)
gets the file's forecast from its own latest week (add_late); its admissions are not bridged.
The file used is copied into the FluSight run record (obshyb_ed.csv) and listed in run.json.
With the config's "ed_bridge" (automation/ed_bridge.py), the admissions forecast of every location whose ED
was replaced is then blended with the ED bridge (that ED forecast x admissions / ED ratio); without the file
nothing is bridged and the admissions forecast stays the model's.

    python -m automation.flusight_ed <submission file> <obshyb_ed.csv> [<data dir>]   # apply a saved file
"""
import hashlib
import io
import json
import os
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from dmaprime.data.panel import to_z
from dmaprime.hubs import flusight as hub
from dmaprime.models.base import Forecast
from automation import ed_bridge

ED_TARGET = 'wk inc flu prop ed visits'
HOSP_TARGET = 'wk inc flu hosp'
ED_FILE = 'flusight_ed.csv'
RECORD_FILE = 'obshyb_ed.csv'
MODEL_ADMISSIONS_FILE = 'admissions_model.csv'   # the model's admissions rows before the ED bridge
RUNS_BRANCH = 'runs-metrocast'          # shadow runs (--no-upload) read SHADOW_BRANCH
SHADOW_BRANCH = 'runs-metrocast-shadow'
WAIT_UNTIL_ET = 21      # a submission waits for the file until 21:00 ET, then goes ahead with HYB's ED
REL_TOL, ABS_TOL = 0.02, 1e-4   # last observed value: ObsHYB's input vs FluSight's data


def _git(*args):
    return subprocess.run(['git', *args], capture_output=True, text=True)


def fetch(reference_date, branch=RUNS_BRANCH):
    """(flusight_ed.csv of the MetroCast run for reference_date on origin/<branch> or None,
    the record branch's commit or None)."""
    shallow = _git('rev-parse', '--is-shallow-repository').stdout.strip() == 'true'
    r = _git('fetch', '-q', *(['--depth', '1'] if shallow else []), 'origin', branch)
    if r.returncode:
        print(f'WARNING: cannot fetch {branch}: {r.stderr.strip()}')
        return None, None
    commit = _git('rev-parse', 'FETCH_HEAD').stdout.strip()
    r = _git('show', f'FETCH_HEAD:{reference_date}/{ED_FILE}')
    if r.returncode:
        return None, commit
    return pd.read_csv(io.StringIO(r.stdout)), commit


def waiting(now=None):
    """True while a submission should still wait for the MetroCast run's file."""
    now = now or datetime.now(ZoneInfo('America/New_York'))
    return now.hour < WAIT_UNTIL_ET


def slug(name):
    return name.lower().replace(' ', '-')


def _state_of(data_dir):
    locs = pd.read_csv(os.path.join(data_dir or hub.DATA_DIR, 'locations.csv'), dtype=str)
    return {code: 'us' if code == 'US' else slug(name) for code, name in zip(locs['location'], locs['location_name'])}


def _quantiles(g):
    """One location's rows of the ED file -> (H, Q) quantiles."""
    v = g.pivot_table(index='horizon', columns='quantile', values='value').sort_index()
    return np.sort(v.to_numpy(), axis=1)


def _data(target, data_dir, last):
    df = pd.read_csv(os.path.join(data_dir or hub.DATA_DIR, hub.TARGETS[target]['file']),
                     dtype={'location': str}, parse_dates=['date'])
    return df.pivot_table(index='date', columns='location', values='value').sort_index().loc[:last]


def _write(df, columns, path):
    order = {t: i for i, t in enumerate(hub.TARGETS)}
    df = df.sort_values(['target', 'location', 'horizon', 'output_type_id'],
                        key=lambda s: s.map(order) if s.name == 'target' else s, kind='stable')
    df[columns].to_csv(path, index=False)


def apply(path, ed, data_dir=None):
    """Replace the ED rows of the submission at path with ObsHYB's where it can (in place).
    Returns (locations replaced, {location: reason} of the ED locations kept from HYB)."""
    df = pd.read_csv(path, dtype={'location': str})
    columns = list(df.columns)
    last = pd.Timestamp(df['reference_date'].iloc[0]) - pd.Timedelta(weeks=1)
    ed = ed[pd.to_datetime(ed['last_date']) == last]
    if len(ed) and not np.allclose(np.sort(ed['quantile'].unique()), hub.QUANTILES):
        raise ValueError(f'{ED_FILE} has quantile levels {sorted(ed["quantile"].unique())}')
    state_of = _state_of(data_dir)
    data = pd.read_csv(os.path.join(data_dir or hub.DATA_DIR, hub.TARGETS[ED_TARGET]['file']),
                       dtype={'location': str}, parse_dates=['date'])
    observed = data[data['date'] == last].set_index('location')['value']

    replaced, kept, values = [], {}, []
    for loc in sorted(df.loc[df['target'] == ED_TARGET, 'location'].unique()):
        g = ed[ed['state'] == state_of.get(loc)]
        if g.empty:
            kept[loc] = f'no ObsHYB forecast from {last:%Y-%m-%d}'
            continue
        ours, theirs = g['last_value'].iloc[0], observed.get(loc, np.nan)
        if not np.isfinite(theirs) or abs(ours - theirs) > max(ABS_TOL, REL_TOL * theirs):
            kept[loc] = f'last value {ours:.5f} (NSSP) vs {theirs:.5f} (FluSight data)'
            continue
        values.append(_quantiles(g))
        replaced.append(loc)
    if replaced:
        fc = Forecast(target=ED_TARGET, last_date=last, locations=replaced, output_type=hub.OUTPUT_TYPE,
                      output_type_ids=hub.QUANTILES, values=np.stack(values))
        new = hub.submission_frame(fc, hub.populations(data_dir))
        old = (df['target'] == ED_TARGET) & df['location'].isin(replaced)
        df = pd.concat([df[~old], new], ignore_index=True)
        _write(df, columns, path)
    return replaced, kept


def add_late(path, ed, data_dir=None):
    """Add ED rows (in place) for the locations the submission at path has no ED forecast for because their
    data stop a week early (no value for the last week, e.g. a state that did not report to NSSP), from the
    ED file's forecast from their own latest week (same target weeks). A location is added only when the
    file's last value matches FluSight's data for that week. Returns ({location: last_date} added,
    {location: reason} not added)."""
    df = pd.read_csv(path, dtype={'location': str})
    columns = list(df.columns)
    last = pd.Timestamp(df['reference_date'].iloc[0]) - pd.Timedelta(weeks=1)
    ed = ed[pd.to_datetime(ed['last_date']) < last]
    data = pd.read_csv(os.path.join(data_dir or hub.DATA_DIR, hub.TARGETS[ED_TARGET]['file']),
                       dtype={'location': str}, parse_dates=['date'])
    values_at = data.pivot_table(index='date', columns='location', values='value')
    have = set(df.loc[df['target'] == ED_TARGET, 'location'])
    state_of = _state_of(data_dir)
    added, skipped, values = {}, {}, []
    for loc in sorted(set(data['location']) - have):
        g = ed[ed['state'] == state_of.get(loc)]
        if g.empty:
            continue   # nothing to add: reported by the submission check as a location without a forecast
        if last in values_at.index and np.isfinite(values_at.at[last, loc]):
            skipped[loc] = f'has data for {last:%Y-%m-%d}'
            continue
        own = pd.Timestamp(g['last_date'].iloc[0])
        ours = g['last_value'].iloc[0]
        theirs = values_at.at[own, loc] if own in values_at.index else np.nan
        if not np.isfinite(theirs) or abs(ours - theirs) > max(ABS_TOL, REL_TOL * theirs):
            skipped[loc] = f'last value {ours:.5f} (NSSP) vs {theirs:.5f} (FluSight data) for {own:%Y-%m-%d}'
            continue
        values.append(_quantiles(g))
        added[loc] = f'{own:%Y-%m-%d}'
    if added:
        fc = Forecast(target=ED_TARGET, last_date=last, locations=list(added), output_type=hub.OUTPUT_TYPE,
                      output_type_ids=hub.QUANTILES, values=np.stack(values))
        new = hub.submission_frame(fc, hub.populations(data_dir))
        _write(pd.concat([df, new], ignore_index=True), columns, path)
    return added, skipped


def bridge_admissions(path, ed, locations, cfg, data_dir=None, info=None):
    """Blend the admissions rows of the submission at path with the ED bridge for the given locations
    (those whose ED rows came from ed), in place. Returns (locations bridged, {location: reason} skipped);
    with info (a dict), info['decline'] = the locations that got the config's decline weights."""
    weights, weeks, method = ed_bridge.check_config(cfg, hub.HORIZONS)
    decline = ed_bridge.check_decline(cfg, hub.HORIZONS)
    df = pd.read_csv(path, dtype={'location': str})
    columns = list(df.columns)
    last = pd.Timestamp(df['reference_date'].iloc[0]) - pd.Timedelta(weeks=1)
    ed = ed[pd.to_datetime(ed['last_date']) == last]
    state_of = _state_of(data_dir)
    r = ed_bridge.ratio(_data(HOSP_TARGET, data_dir, last), _data(ED_TARGET, data_dir, last), weeks)
    hosp = df[df['target'] == HOSP_TARGET]
    bridged, skipped, model, bridge = [], {}, [], []
    for loc in sorted(set(locations) & set(hosp['location'])):
        if not np.isfinite(r.get(loc, np.nan)):
            skipped[loc] = f'no admissions / ED ratio over the last {weeks} weeks'
            continue
        v = hosp[hosp['location'] == loc].pivot_table(index='horizon', columns='output_type_id', values='value').sort_index()
        model.append(np.sort(v.to_numpy(dtype=float), axis=1))
        bridge.append(_quantiles(ed[ed['state'] == state_of[loc]]) * r[loc])
        bridged.append(loc)
    falling = []
    if bridged and decline:
        dl_locs, threshold, _ = decline
        hosp = _data(HOSP_TARGET, data_dir, last)
        hosp_z = pd.DataFrame(to_z(hosp, hub.TARGETS[HOSP_TARGET]), index=hosp.index, columns=hosp.columns)
        g = ed_bridge.trailing_growth(hosp_z, last)
        falling = [loc for loc in bridged if loc in dl_locs and g.get(loc, np.nan) < threshold]
    if info is not None:
        info['decline'] = falling
    if bridged:
        values = ed_bridge.blend(np.stack(model), np.stack(bridge), weights, method, hub.QUANTILES)
        if falling:
            rows = [bridged.index(loc) for loc in falling]
            values[rows] = ed_bridge.blend(np.stack(model)[rows], np.stack(bridge)[rows], decline[2], method,
                                           hub.QUANTILES)
        fc = Forecast(target=HOSP_TARGET, last_date=last, locations=bridged, output_type=hub.OUTPUT_TYPE,
                      output_type_ids=hub.QUANTILES, values=values)
        new = hub.submission_frame(fc, hub.populations(data_dir))
        old = (df['target'] == HOSP_TARGET) & df['location'].isin(bridged)
        _write(pd.concat([df[~old], new], ignore_index=True), columns, path)
    return bridged, skipped


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def use_obshyb_ed(path, ed, commit, summary, branch=RUNS_BRANCH, bridge=None):
    """Apply ed to the recorded submission at path (and, with bridge, the config's "ed_bridge", blend
    the admissions forecasts of those locations with the ED bridge); copy it into the run record and
    update run.json."""
    replaced, kept = apply(path, ed)
    late, late_skipped = add_late(path, ed)
    run_dir = os.path.dirname(path)
    if bridge:
        df = pd.read_csv(path, dtype={'location': str})
        df[df['target'] == HOSP_TARGET].to_csv(os.path.join(run_dir, MODEL_ADMISSIONS_FILE), index=False)
    info = {}
    bridged, skipped = bridge_admissions(path, ed, replaced, bridge, info=info) if bridge else ([], {})
    ed.to_csv(os.path.join(run_dir, RECORD_FILE), index=False)
    run_json = os.path.join(run_dir, 'run.json')
    if os.path.exists(run_json):
        with open(run_json) as f:
            record = json.load(f)
        record['submission']['sha256'] = sha256(path)
        record['ed_obshyb'] = {'file': RECORD_FILE, 'sha256': sha256(os.path.join(run_dir, RECORD_FILE)),
                               'branch': branch, 'commit': commit, 'replaced': replaced, 'kept': kept,
                               **({'late': late} if late else {}),
                               **({'late_skipped': late_skipped} if late_skipped else {})}
        if bridge:
            record['ed_bridge'] = {'config': bridge, 'bridged': bridged, 'skipped': skipped,
                                   **({'decline': info['decline']} if bridge.get('decline') else {}),
                                   'model_file': MODEL_ADMISSIONS_FILE,
                                   'model_sha256': sha256(os.path.join(run_dir, MODEL_ADMISSIONS_FILE))}
        with open(run_json, 'w', encoding='utf-8') as f:
            json.dump(record, f, indent=2)
    summary.append(f'ED: DMAPRIME-ObsHYB for {len(replaced) + len(late)} locations ({branch}@{(commit or "")[:7]})')
    if late:
        summary.append(f'WARNING: ED data a week behind for {len(late)} locations, forecast from their latest week '
                       '(admissions not bridged there): ' + ', '.join(f'{k} (from {v})' for k, v in late.items()))
    if late_skipped:
        summary.append(f'WARNING: ED not added for {len(late_skipped)} locations with no forecast: '
                       + '; '.join(f'{k} ({v})' for k, v in late_skipped.items()))
    if kept:
        summary.append(f'WARNING: ED kept from HYB for {len(kept)} locations: '
                       + '; '.join(f'{k} ({v})' for k, v in kept.items()))
    if bridge:
        summary.append(f'Admissions: ED bridge for {len(bridged)} locations (weight {bridge["weight"]}, '
                       f'{bridge.get("method", "quantile")}, {bridge.get("weeks", 2)} weeks)')
        if bridge.get('decline'):
            summary.append(f'Admissions: decline weight {bridge["decline"]["weight"]} for '
                           f'{", ".join(info["decline"]) or "no location"} (trailing growth < {bridge["decline"]["growth"]})')
        if skipped:
            summary.append(f'WARNING: admissions not bridged for {len(skipped)} locations: '
                           + '; '.join(f'{k} ({v})' for k, v in skipped.items()))


def main():
    """python -m automation.flusight_ed <submission> <obshyb_ed.csv> [data dir]: apply a recorded ED file to a
    reproduced submission and, when the run.json next to the ED file records "ed_bridge", the same bridge."""
    path, ed_path = sys.argv[1:3]
    data_dir = sys.argv[3] if len(sys.argv) > 3 else None
    ed = pd.read_csv(ed_path)
    replaced, kept = apply(path, ed, data_dir)
    print(f'ED replaced for {len(replaced)} locations; kept from HYB: {kept}')
    late, late_skipped = add_late(path, ed, data_dir)
    if late or late_skipped:
        print(f'ED added from a week behind: {late}; not added: {late_skipped}')
    run_json = os.path.join(os.path.dirname(ed_path), 'run.json')
    cfg = None
    if os.path.exists(run_json):
        with open(run_json) as f:
            cfg = (json.load(f).get('ed_bridge') or {}).get('config')
    if cfg:
        info = {}
        bridged, skipped = bridge_admissions(path, ed, replaced, cfg, data_dir, info=info)
        print(f'admissions bridged for {len(bridged)} locations ({cfg}); skipped: {skipped}; '
              f'decline weights: {info.get("decline")}')


if __name__ == '__main__':
    main()
