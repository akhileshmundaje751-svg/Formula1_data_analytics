# Builds monza_laps.csv from the three OpenF1 files (session 9157) in data/raw/.
# Tyre age = tyre_age_at_start + (lap - stint first lap); pit-in = lap before a pit-out lap;
# weather = nearest reading in time to each lap start.
import pandas as pd, numpy as np, sys
d = sys.argv[1] if len(sys.argv) > 1 else 'data/raw'
L = pd.read_csv(f'{d}/monza_2023_laps.csv'); S = pd.read_csv(f'{d}/monza_2023_stints.csv'); W = pd.read_csv(f'{d}/monza_2023_weather.csv')
L = L[L.lap_duration.notna()].copy()
# stint for every lap
rows = []
for _, r in L.iterrows():
    st = S[(S.driver_number == r.driver_number) & (S.lap_start <= r.lap_number) & (S.lap_end >= r.lap_number)]
    st = st.iloc[0] if len(st) else None
    rows.append((st.compound if st is not None else None, st.lap_start if st is not None else np.nan,
                 st.tyre_age_at_start + r.lap_number - st.lap_start if st is not None else np.nan))
L['compound'], L['stint_start'], L['tyre_age'] = zip(*rows)
L = L.sort_values(['driver_number', 'lap_number']).reset_index(drop=True)
# pit-in lap = the lap just before a pit-out lap of the same driver
nxt = L.groupby('driver_number').is_pit_out_lap.shift(-1)
nxt_lap = L.groupby('driver_number').lap_number.shift(-1)
L['is_pit_in_lap'] = (nxt == True) & (nxt_lap == L.lap_number + 1)
# weather: nearest reading in time
L['t'] = pd.to_datetime(L.date_start, utc=True, format='ISO8601'); W['t'] = pd.to_datetime(W.date, utc=True, format='ISO8601')
L = pd.merge_asof(L.sort_values('t'), W.sort_values('t')[['t', 'track_temperature', 'air_temperature', 'humidity']], on='t', direction='nearest')
L = L.sort_values(['driver_number', 'lap_number']).reset_index(drop=True)
cols = ['driver_number', 'lap_number', 'lap_duration', 'is_pit_out_lap', 'is_pit_in_lap', 'compound', 'stint_start', 'tyre_age', 'track_temperature', 'air_temperature', 'humidity']
L[cols].to_csv('data/monza_laps.csv', index=False)
print(L[cols].shape, 'missing compound', L.compound.isna().sum(), 'pit-out', L.is_pit_out_lap.sum(), 'pit-in', L.is_pit_in_lap.sum())
