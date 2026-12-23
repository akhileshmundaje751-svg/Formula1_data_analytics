# Lap-Time Performance and Tyre Characteristics in Formula One Racing

Data and code for the study **"A Study of Lap-Time Performance and Tyre Characteristics in Formula One Racing"**, presented at the conference *Frontiers in Science, Technology, and Sustainable Innovation*.

Department of Mechanical Engineering, The National Institute of Engineering (NIE), Mysuru.
Faculty guide: Dr. Latha B M.

## What the study shows

Using all 948 laps of the 2023 Italian Grand Prix (Monza), a straight-line fit suggests that older tyres are *faster* (−0.077 s per lap of tyre age). This contradicts tyre degradation. The cause is 25 pit-out laps: they are run on near-new tyres but take about 107 s instead of about 87 s. On 869 clean laps, the slope becomes +0.014 s per lap, as expected.

Three regressors (linear regression, decision tree, random forest), a slow-lap classifier and K-means clustering were then tested on drivers held out from training. The random forest scores best overall (MAE 1.28 s), but its accuracy comes from recognising pit-out laps rather than from tyre wear. On ordinary laps it is less accurate than simply predicting the median lap time (0.81 s vs 0.60 s).

## Repository structure

```
data/
  raw/
    monza_2023_laps.csv      OpenF1 laps    (968 rows: lap and sector times, speed traps, pit-out flag)
    monza_2023_stints.csv    OpenF1 stints  (45 rows: compound, first/last lap, tyre age at fitting)
    monza_2023_weather.csv   OpenF1 weather (156 rows: one reading per minute)
  monza_laps.csv             merged lap-level table used in the analysis (948 laps)
build_table.py               builds data/monza_laps.csv from the three raw files
analysis.py                  reproduces every number and figure in the paper
figures/                     figures produced by analysis.py
requirements.txt
```

## Data source

All data come from the [OpenF1 API](https://openf1.org), an unofficial, community-run source of Formula One timing data. Race session: 2023 Italian Grand Prix, `meeting_key = 1218`, `session_key = 9157`. The raw files were downloaded from:

```
https://api.openf1.org/v1/laps?session_key=9157
https://api.openf1.org/v1/stints?session_key=9157
https://api.openf1.org/v1/weather?session_key=9157
```

This project is not affiliated with Formula One or any of its companies.

## How the merged table is built

`build_table.py` keeps the 948 laps that have a recorded lap time (19 drivers; car 22 retired on the formation lap) and adds:

- **compound** and **tyre age**: tyre age = tyre age at fitting + (lap number − first lap of the stint)
- **pit-in flag**: the lap immediately before a pit-out lap of the same driver
- **weather**: track temperature, air temperature and humidity from the reading nearest in time to the start of each lap

## Reproducing the results

Requires Python 3.9 or later.

```bash
pip install -r requirements.txt
python build_table.py        # writes data/monza_laps.csv
python analysis.py           # prints all results and writes figures/ (about 1 minute)
python analysis.py --stability   # optional: repeats the models over 50 seeds and 100 driver splits (slower)
```

The models use a fixed random seed (42), and the test set holds out five complete drivers (cars 1, 2, 14, 20 and 27).

## Licence

Code: MIT licence (see `LICENSE`). Data: obtained from OpenF1; please consult OpenF1's own terms before reusing it.
