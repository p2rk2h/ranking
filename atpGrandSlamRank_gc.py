"""
Bradley-Terry ranking from Grand Slam matches
Dynamically loads yearly CSVs from https://github.com/beta2k/tennis_atp
debugging and improvement by Gemini, Grok, and Claude.
"""

import pandas as pd
import numpy as np
# from pathlib import Path
from scipy.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 1. Configuration
# ============================================================
# DATA_DIR = Path(".")                   # folder containing the 4 csv files
# YEARS = [1981, 1982, 1983, 1984]
START_YEAR = 1981                       # change these two numbers
END_YEAR   = 1984

MIN_MATCHES = 6                        # lower threshold because sample is smaller
TOP_N = 15

BASE_URL = "https://raw.githubusercontent.com/beta2k/tennis_atp/master/atp_matches_{}.csv"

'''
# ============================================================
# 2. Load the four yearly files
# ============================================================
dfs = []
for year in YEARS:
    f = DATA_DIR / f"atp_matches_{year}.csv"
    if f.exists():
        print(f"Loading {f.name} ...")
        dfs.append(pd.read_csv(f, low_memory=False))
    else:
        print(f"Warning: {f} not found")

if not dfs:
    raise FileNotFoundError("No match files found. Check DATA_DIR and filenames.")
'''

# ============================================================
# 2. Load files dynamically
# ============================================================
if START_YEAR > END_YEAR:
    raise ValueError(f"START_YEAR ({START_YEAR}) cannot be greater than END_YEAR ({END_YEAR})")

dfs = []
loaded_years = []
missing_years = []

print(f"Attempting to load Grand Slam data from {START_YEAR} to {END_YEAR} ...\n")

for year in range(START_YEAR, END_YEAR + 1):
    url = BASE_URL.format(year)
    try:
        df_year = pd.read_csv(url, low_memory=False)
        dfs.append(df_year)
        loaded_years.append(year)
        print(f"  ✓ {year}  ({len(df_year):,} matches)")
    except Exception as e:
        missing_years.append(year)
        print(f"  ✗ {year}  – file not found or unreadable")

if not dfs:
    raise FileNotFoundError(
        f"No CSV files could be loaded for the range {START_YEAR}–{END_YEAR}.\n"
        f"The repository https://github.com/beta2k/tennis_atp appears to contain "
        f"files mainly from the late 1960s up to around 2017."
    )

print(f"\nSuccessfully loaded years: {loaded_years}")
if missing_years:
    print(f"Missing years (skipped): {missing_years}")

df = pd.concat(dfs, ignore_index=True)
print(f"\nTotal matches loaded: {len(df):,}")

# ============================================================
# 3. Keep only Grand Slams
# ============================================================
gs = df[df["tourney_level"] == "G"].copy()

print(f"Grand Slam matches: {len(gs):,}")
# print(f"Date range: {gs['tourney_date'].min()} → {gs['tourney_date'].max()}")
# Optional: show which tournaments were kept
# print("\nTournaments included:")
# print(gs.groupby(["tourney_name", "tourney_date"]).size().sort_index())

if len(gs) > 0:
    print(f"Date range: {gs['tourney_date'].min()} → {gs['tourney_date'].max()}")
    print("\nTournaments included:")
    print(gs.groupby(["tourney_name", "tourney_date"]).size().sort_index())



# ============================================================
# 4. Build win/loss counts
# ============================================================
winner = gs["winner_name"]
loser  = gs["loser_name"]

players = pd.Index(sorted(set(winner) | set(loser)))
player_idx = {p: i for i, p in enumerate(players)}
n = len(players)

wins = np.zeros((n, n), dtype=int)

for w, l in zip(winner, loser):
    i, j = player_idx[w], player_idx[l]
    wins[i, j] += 1

# Keep only players with enough matches
matches = wins.sum(axis=1) + wins.sum(axis=0)
keep = matches >= MIN_MATCHES
kept_players = players[keep]
wins = wins[np.ix_(keep, keep)]
n = len(kept_players)

print(f"\nPlayers with ≥ {MIN_MATCHES} Grand Slam matches: {n}")

# ============================================================
# 5. Bradley-Terry model
# ============================================================
def neg_log_likelihood(theta):
    s = np.concatenate([[0.0], theta])          # fix first player at 0
    logits = s[:, None] - s[None, :]
    probs = 1.0 / (1.0 + np.exp(-logits))
    probs = np.clip(probs, 1e-12, 1 - 1e-12)
    ll = np.sum(wins * np.log(probs))
    return -ll

init = np.zeros(n - 1)
res = minimize(neg_log_likelihood, init, method="L-BFGS-B")
strengths = np.concatenate([[0.0], res.x])

# Scale to a familiar range (optional)
strengths = 1500 + 400 * (strengths - strengths.mean()) / strengths.std()

ranking = pd.Series(strengths, index=kept_players).sort_values(ascending=False)

# ============================================================
# 6. Results
# ============================================================
print("\n=== Top players by Bradley-Terry (Grand Slams 1981–1984) ===")
print(ranking.head(TOP_N).round(0).astype(int).to_string())

print("\n=== Bottom of the kept list ===")
print(ranking.tail(5).round(0).astype(int).to_string())