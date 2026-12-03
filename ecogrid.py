"""EcoGrid: household electricity scheduling, 15-minute time steps.
Run: python3 -m streamlit run ecogrid.py
Demo data are synthetic. Official API mode is historical replay, not a forecast.
"""
from datetime import date, timedelta
from io import StringIO
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
import requests

DT = 0.25
HOURS = 32
N = int(HOURS / DT)
ZONE = 'Europe/Helsinki'
DEFAULT = pd.DataFrame([
    ['Washing Machine', 1.5, 2.0, 8.0, 22.0],
    ['Dishwasher', 1.2, 2.0, 8.0, 23.0],
    ['Dryer', 2.5, 1.0, 8.0, 23.0],
    ['EV Charging', 3.5, 4.0, 18.0, 31.0],
], columns=['Appliance', 'Power (kW)', 'Duration (h)', 'Earliest (h)', 'Deadline (h)'])


def timeline(day):
    start = pd.Timestamp(day).tz_localize(ZONE)
    return pd.date_range(start, periods=N, freq='15min')


def demo_data(day):
    idx = timeline(day)
    h = np.arange(N) * DT % 24
    # Artificial curves intentionally create different low-price and low-carbon windows.
    price = np.interp(h, [0, 4, 7, 9, 12, 16, 19, 22, 24],
                      [0.07, 0.025, 0.09, 0.23, 0.13, 0.10, 0.28, 0.12, 0.07])
    carbon = np.interp(h, [0, 4, 7, 9, 12, 16, 19, 22, 24],
                       [65, 89, 72, 51, 32, 15, 66, 75, 65])
    return pd.DataFrame({'price_eur_kwh': price, 'carbon_g_kwh': carbon}, index=idx)


def validate_data(df, idx):
    df = df.sort_index()
    if df.index.has_duplicates:
        raise ValueError('Duplicate timestamps in electricity data.')
    df = df.reindex(idx)
    if df.isna().any().any() or not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError('Missing or invalid data: all 128 quarter-hour slots are required. No silent interpolation.')
    if (df['carbon_g_kwh'] < 0).any():
        raise ValueError('Carbon intensity must be non-negative.')
    return df


def parse_entsoe(xml):
    root = ET.fromstring(xml)
    # Strip namespaces, retaining ENTSO-E's dotted element names.
    for elem in root.iter():
        elem.tag = elem.tag.split('}')[-1]
    values = {}
    for series in root.findall('.//TimeSeries'):
        curve = series.findtext('curveType', 'A01')
        for period in series.findall('Period'):
            start = pd.Timestamp(period.findtext('timeInterval/start'))
            end = pd.Timestamp(period.findtext('timeInterval/end'))
            step = pd.Timedelta(period.findtext('resolution'))
            if step not in (pd.Timedelta(minutes=15), pd.Timedelta(hours=1)):
                raise ValueError('Unsupported ENTSO-E time resolution.')
            points = {int(p.findtext('position')): float(p.findtext('price.amount')) / 1000
                      for p in period.findall('Point')}
            prev = None
            for j, stamp in enumerate(pd.date_range(start, end, freq=step, inclusive='left'), 1):
                if j in points:
                    prev = points[j]
                elif curve != 'A03':
                    prev = None
                if prev is None:
                    continue
                for q in pd.date_range(stamp, stamp + step, freq='15min', inclusive='left'):
                    if q in values and not np.isclose(values[q], prev):
                        raise ValueError('Conflicting electricity prices from API.')
                    values[q] = prev
    if not values:
        raise ValueError('ENTSO-E returned no price data. Check token and date.')
    return pd.Series(values, name='price_eur_kwh', dtype=float)


def fetch_official(day, entsoe_token, fingrid_key):
    idx = timeline(day)
    start, end = idx[0].tz_convert('UTC'), (idx[-1] + pd.Timedelta(minutes=15)).tz_convert('UTC')
    fmt = lambda t: t.strftime('%Y%m%d%H%M')
    iso = lambda t: t.strftime('%Y-%m-%dT%H:%M:%SZ')
    r = requests.get('https://web-api.tp.entsoe.eu/api', params={
        'securityToken': entsoe_token, 'documentType': 'A44',
        'in_Domain': '10YFI-1--------U', 'out_Domain': '10YFI-1--------U',
        'periodStart': fmt(start), 'periodEnd': fmt(end)}, timeout=30)
    if not r.ok:
        raise ValueError(f'ENTSO-E request failed (HTTP {r.status_code}). Check token and date.')
    price = parse_entsoe(r.content)
    r = requests.get('https://data.fingrid.fi/api/datasets/396/data',
                     headers={'x-api-key': fingrid_key}, params={
                         'startTime': iso(start), 'endTime': iso(end), 'pageSize': 1000}, timeout=30)
    if not r.ok:
        raise ValueError(f'Fingrid request failed (HTTP {r.status_code}). Check API key and date.')
    records = r.json()
    if isinstance(records, dict):
        records = records.get('data', [])
    if not records:
        raise ValueError('Fingrid returned no data.')
    carbon = pd.DataFrame(records)
    carbon.index = pd.to_datetime(carbon['startTime'], utc=True)
    carbon = carbon['value'].astype(float).rename('carbon_g_kwh')
    df = pd.concat([price, carbon], axis=1)
    df.index = df.index.tz_convert(ZONE)
    return validate_data(df, idx)


def load_csv(text, day):
    df = pd.read_csv(StringIO(text))
    required = ['timestamp', 'price_eur_kwh', 'carbon_g_kwh']
    if not all(col in df.columns for col in required):
        raise ValueError('CSV must contain timestamp, price_eur_kwh, carbon_g_kwh.')
    df.index = pd.to_datetime(df['timestamp'], utc=True).dt.tz_convert(ZONE)
    return validate_data(df[required[1:]].astype(float), timeline(day))


class Scheduler:
    """Binary variables represent each permitted appliance starting time.
    Solve linear integer constraints and exact min/max normalization via SciPy/HiGHS.
    """
    def __init__(self, df, appliances, power_limit, dependency):
        self.df = df
        self.devices = []
        self.candidates = []
        self.groups = []
        price = df['price_eur_kwh'].to_numpy()
        carbon = df['carbon_g_kwh'].to_numpy()
        if not np.isfinite(power_limit) or power_limit <= 0:
            raise ValueError('Power limit must be positive.')
        if len(appliances) == 0:
            raise ValueError('Add at least one appliance.')
        for row in appliances.itertuples(index=False, name=None):
            name, power, duration, earliest, deadline = row
            name = str(name).strip()
            if not name or name in [d[0] for d in self.devices]:
                raise ValueError('Appliance names must be nonempty and unique.')
            try:
                power, duration, earliest, deadline = map(float, (power, duration, earliest, deadline))
            except (TypeError, ValueError):
                raise ValueError(f'Invalid appliance parameters: {name}') from None
            if not np.isfinite([power, duration, earliest, deadline]).all() or power <= 0 or duration <= 0:
                raise ValueError(f'Invalid appliance parameters: {name}')
            if any(abs(v / DT - round(v / DT)) > 1e-7 for v in (duration, earliest, deadline)):
                raise ValueError(f'{name}: times must be multiples of 0.25 hours.')
            length, lo, hi = (int(round(x / DT)) for x in (duration, earliest, deadline))
            if lo < 0 or hi > N or hi - lo < length:
                raise ValueError(f'{name}: operating window is too short or outside the 32-hour horizon.')
            if power > power_limit:
                raise ValueError(f'{name}: power exceeds the household limit.')
            d = len(self.devices)
            self.devices.append((name, power, length))
            group = []
            for start in range(lo, hi - length + 1):
                group.append(len(self.candidates))
                stop = start + length
                self.candidates.append((d, start, stop, power * DT * price[start:stop].sum(),
                                        power * DT * carbon[start:stop].sum()))
            self.groups.append(group)
        self.cost = np.array([c[3] for c in self.candidates])
        self.carbon = np.array([c[4] for c in self.candidates])
        self.starts = np.array([c[1] for c in self.candidates], dtype=float)
        names = [d[0].lower() for d in self.devices]
        pairs = []
        if dependency and 'washing machine' in names and 'dryer' in names:
            pairs.append((names.index('washing machine'), names.index('dryer')))
        rows = len(self.devices) + N + len(pairs)
        A = lil_matrix((rows, len(self.candidates)))
        lower = np.full(rows, -np.inf)
        upper = np.full(rows, np.inf)
        for d, group in enumerate(self.groups):
            A[d, group] = 1
            lower[d] = upper[d] = 1
        offset = len(self.devices)
        upper[offset:offset + N] = power_limit
        for j, (d, start, stop, _, _) in enumerate(self.candidates):
            A[offset + start:offset + stop, j] = self.devices[d][1]
        for k, (before, after) in enumerate(pairs):
            r = offset + N + k
            for j in self.groups[before]:
                A[r, j] = self.candidates[j][2]
            for j in self.groups[after]:
                A[r, j] = -self.candidates[j][1]
            upper[r] = 0
        self.constraints = LinearConstraint(A.tocsr(), lower, upper)
        self.bounds = Bounds(0, 1)
        self.integrality = np.ones(len(self.candidates), dtype=int)
        self.power_limit = power_limit

    def solve(self, objective):
        result = milp(c=np.asarray(objective, dtype=float), integrality=self.integrality,
                      bounds=self.bounds, constraints=self.constraints,
                      options={'time_limit': 15.0, 'mip_rel_gap': 0.0})
        if result.status == 2:
            raise ValueError('No feasible schedule. Extend a time window or increase the power limit.')
        if not result.success or result.x is None:
            raise ValueError('Solver could not certify an optimum. Simplify the appliance settings and try again.')
        x = (result.x > 0.5).astype(int)
        vals = self.constraints.A @ x
        if np.any(vals < self.constraints.lb - 1e-7) or np.any(vals > self.constraints.ub + 1e-7):
            raise ValueError('Solver returned an invalid schedule.')
        return x

    def metrics(self, x):
        load = np.zeros(N)
        rows = []
        for j in np.flatnonzero(x):
            d, start, stop, c, e = self.candidates[j]
            name, power, length = self.devices[d]
            load[start:stop] += power
            begin = self.df.index[start]
            end = self.df.index[0] + pd.Timedelta(minutes=15 * stop)
            rows.append({'Appliance': name, 'Start': begin, 'End': end,
                         'Cost (€)': c, 'CO₂ (g)': e})
        return {'Cost (€)': float(self.cost @ x), 'CO₂ (g)': float(self.carbon @ x),
                'Peak (kW)': float(load.max()), 'Energy (kWh)': float(load.sum() * DT),
                'rows': pd.DataFrame(rows), 'load': load}

    def optimize(self, alpha):
        if not 0 <= alpha <= 1:
            raise ValueError('Weight must be within 0 and 1.')
        xc, xe = self.solve(self.cost), self.solve(self.carbon)
        cmin, cmax = self.cost @ xc, self.cost @ self.solve(-self.cost)
        emin, emax = self.carbon @ xe, self.carbon @ self.solve(-self.carbon)
        cr, er = cmax - cmin, emax - emin
        cn = self.cost / cr if cr > 1e-10 else np.zeros_like(self.cost)
        en = self.carbon / er if er > 1e-10 else np.zeros_like(self.carbon)
        x = self.solve(alpha * cn + (1-alpha) * en)
        # Earliest feasible schedule is a transparent comparison baseline.
        xb = self.solve(self.starts)
        return {'Earliest feasible baseline': self.metrics(xb), 'Cost only': self.metrics(xc),
                'Carbon only': self.metrics(xe), 'Selected preference': self.metrics(x)}, x


def main():
    import streamlit as st
    import plotly.express as px
    st.set_page_config(page_title='EcoGrid | Smart Energy Optimizer', page_icon='🌿', layout='wide')
    st.title('EcoGrid — Smart Energy and Carbon Optimization')
    st.caption('Household energy scheduling | Finland | 15-minute intervals | 32-hour planning horizon')
    with st.sidebar:
        st.header('Data source')
        mode = st.radio('Mode', ['Synthetic demo', 'Official APIs — historical replay', 'CSV — historical replay'])
        yesterday = pd.Timestamp.now(tz=ZONE).date() - timedelta(days=2)
        day = st.date_input('Start date (Finland)', value=yesterday, max_value=yesterday if mode != 'Synthetic demo' else None)
        st.caption('The 32-hour horizon extends to 08:00 on the following day (except daylight-saving transitions).')
        st.markdown('[ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) · [Fingrid dataset 396](https://data.fingrid.fi/en/datasets/396)')
        if mode == 'Official APIs — historical replay':
            token = st.text_input('ENTSO-E security token', type='password')
            key = st.text_input('Fingrid API key', type='password')
            if st.button('Fetch official data'):
                if not token or not key:
                    st.error('Both API credentials are required.')
                else:
                    try:
                        with st.spinner('Fetching historical electricity data…'):
                            st.session_state['official'] = (day, fetch_official(day, token, key))
                    except requests.RequestException:
                        st.error('Network request failed. Check your connection and retry.')
                    except (ValueError, KeyError, ET.ParseError, TypeError) as exc:
                        st.error(str(exc))
        elif mode == 'CSV — historical replay':
            upload = st.file_uploader('Upload aligned CSV', type='csv')
            st.caption('Columns: timestamp (ISO 8601 with offset), price_eur_kwh, carbon_g_kwh.')
    if mode == 'Synthetic demo':
        df = demo_data(day)
        st.warning('SYNTHETIC DEMO DATA — not actual Finnish electricity prices or emissions.')
    elif mode == 'Official APIs — historical replay':
        stored = st.session_state.get('official')
        if stored is None or stored[0] != day:
            st.info('Enter both API credentials and fetch the selected historical date.')
            st.stop()
        df = stored[1]
        st.info('Official historical replay: ENTSO-E day-ahead prices + Fingrid consumption emission factor (396). Not a future forecast.')
    else:
        if upload is None:
            st.info('Upload a timestamp-aligned CSV to continue.')
            st.stop()
        try:
            df = load_csv(upload.getvalue().decode('utf-8-sig'), day)
        except (ValueError, KeyError, UnicodeError) as exc:
            st.error(str(exc)); st.stop()
        st.info('User-supplied historical CSV. Source and authenticity are not independently verified.')
    # Display actual Finnish local timestamp strings; avoid browser timezone conversion.
    plot_df = df.copy()
    plot_df.index = plot_df.index.strftime('%m-%d %H:%M %z')
    st.subheader('1. Electricity data')
    left, right = st.columns(2)
    with left:
        st.markdown('**Electricity price (€/kWh)**')
        st.line_chart(plot_df['price_eur_kwh'], color='#3778b0')
    with right:
        st.markdown('**Carbon intensity (gCO₂/kWh)**')
        st.line_chart(plot_df['carbon_g_kwh'], color='#278b65')
    csv = df.rename_axis('timestamp').reset_index().to_csv(index=False)
    st.download_button('Download input data (CSV)', csv, file_name='electricity_data.csv', mime='text/csv')
    st.subheader('2. Appliance configuration')
    st.caption('Times are elapsed hours from midnight on the selected date. 31 = 07:00 next day on a normal day. Use 0.25-hour increments. Default appliance parameters are assumptions.')
    appliances = st.data_editor(DEFAULT, hide_index=True, num_rows='dynamic', use_container_width=True,
        column_config={name: st.column_config.NumberColumn(name, step=0.25, min_value=0.0,
                       max_value=float(HOURS) if name != 'Power (kW)' else None)
                       for name in DEFAULT.columns[1:]}, key='appliances')
    col1, col2 = st.columns(2)
    with col1:
        limit = st.number_input('Maximum combined appliance power (kW)', min_value=0.25, value=5.0, step=0.25)
    with col2:
        dependency = st.checkbox('Dryer must start after washing finishes', value=True)
    st.subheader('3. Optimization preference')
    alpha_pct = st.slider('Cost priority (%)', 0, 100, 50, 5)
    st.caption(f'Economic priority: {alpha_pct}% | Carbon priority: {100-alpha_pct}%')
    st.markdown('**The schedule updates automatically when preferences or constraints change.**')
    try:
        with st.spinner('Optimizing feasible schedules…'):
            scheduler = Scheduler(df, appliances, limit, dependency)
            results, _ = scheduler.optimize(alpha_pct / 100)
    except (ValueError, TypeError) as exc:
        st.error(str(exc)); st.stop()
    selected = results['Selected preference']
    baseline = results['Earliest feasible baseline']
    st.subheader('4. Optimized schedule')
    a, b, c, d = st.columns(4)
    a.metric('Estimated energy cost', f"€{selected['Cost (€)']:.2f}", f"€{selected['Cost (€)']-baseline['Cost (€)']:+.2f} vs baseline", delta_color='inverse')
    b.metric('Estimated CO₂', f"{selected['CO₂ (g)']:.0f} g", f"{selected['CO₂ (g)']-baseline['CO₂ (g)']:+.0f} g vs baseline", delta_color='inverse')
    c.metric('Peak appliance power', f"{selected['Peak (kW)']:.2f} kW")
    d.metric('Total energy', f"{selected['Energy (kWh)']:.2f} kWh")
    schedule = selected['rows'].copy()
    # Use numeric elapsed hours in timeline for unambiguous day boundaries.
    schedule['Start hour'] = (schedule['Start'] - df.index[0]).dt.total_seconds() / 3600
    schedule['Duration'] = (schedule['End'] - schedule['Start']).dt.total_seconds() / 3600
    chart = px.bar(schedule, x='Duration', y='Appliance', base='Start hour', color='Appliance',
                   orientation='h', color_discrete_sequence=['#3778b0','#278b65','#c19a54','#7b8ba4'],
                   hover_data={'Start hour': True, 'Duration': True, 'Start': False, 'End': False})
    chart.update_layout(showlegend=False, height=300, xaxis_title='Hours from start of planning horizon', yaxis_title=None,
                        xaxis=dict(range=[0, HOURS], tick0=0, dtick=4), yaxis=dict(autorange='reversed'), margin=dict(l=10,r=10,t=10,b=10))
    st.plotly_chart(chart, use_container_width=True)
    for column in ['Start','End']:
        schedule[column] = schedule[column].dt.strftime('%Y-%m-%d %H:%M %Z')
    st.dataframe(schedule[['Appliance','Start','End','Cost (€)','CO₂ (g)']].round(3), hide_index=True, use_container_width=True)
    st.success('All selected appliances meet their time, continuity, dependency and combined power constraints.')
    st.subheader('5. Strategy comparison')
    comparison = pd.DataFrame([{ 'Strategy': name, **{k: val[k] for k in ['Cost (€)','CO₂ (g)','Peak (kW)','Energy (kWh)']}} for name,val in results.items()])
    st.dataframe(comparison.round(3), hide_index=True, use_container_width=True)
    st.download_button('Download comparison (CSV)', comparison.to_csv(index=False), 'strategy_comparison.csv', 'text/csv')
    st.caption('Baseline minimizes total starting times subject to the same constraints; it is not measured household behavior. Costs exclude taxes, network fees and retail margins. Emissions are estimated using average grid intensity, not marginal avoided emissions. This software recommends schedules; no physical appliance is controlled.')
    with st.expander('Model details'):
        st.latex(r'C=\sum_t P_t\Delta t\,p_t,\qquad E=\sum_t P_t\Delta t\,e_t')
        st.latex(r'\min F=\alpha C_{\rm norm}+(1-\alpha)E_{\rm norm}')
        st.write('Binary start-time variables and mixed-integer linear programming (SciPy HiGHS). Min/max values are computed over the feasible set. Constant indicators contribute zero. The solver only reports certified optimal solutions within its numerical tolerance.')


if __name__ == '__main__':
    main()
