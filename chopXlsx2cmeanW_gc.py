#!/usr/bin/env python3
"""
Chopin 2025 – Five scoring methods, each compared with the official CMEAN result
Official CMEAN | Olympic | Median | IQR-clamped | Juror Z-score (JST)

Every table is anchored on the official method: the first entry of METHODS is
the reference, and every other method is reported as who would DROP / ENTER
relative to the official cut.  To add a sixth method: write its scoring
function, add a column in load_stage(), add one line to METHODS.
debugging and improvement by Gemini, Grok, and Claude.
"""

import openpyxl
import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
EXCEL_PATH = "Chopin_2025_Raw_Jury_Scores.xlsx"
JURORS = ['AE', 'DS', 'EP', 'GO', 'JA', 'JR', 'KJ', 'KK', 'KP',
          'MB', 'MK', 'NG', 'PP', 'RM', 'SC', 'WS', 'YA']

# column in the stage DataFrame -> (flag, display name, decimals)
# The FIRST entry is the reference (official) method.
METHODS = {
    'official': ('OFF', 'Official', 2),
    'olympic':  ('OLY', 'Olympic',  2),
    'median':   ('MED', 'Median',   2),
    'iqr':      ('IQR', 'IQR',      2),
    'juror_z':  ('JST', 'JST',      3),
}

# Weights of the final cumulative score (Stage 1, 2, 3, Final).  With these the
# official method reproduces the published result: Lu 22.43, Chen 22.15, Wang 21.44.
FINAL_WEIGHTS = (0.10, 0.20, 0.35, 0.35)

# ------------------------------------------------------------------
# Scoring functions (per-pianist)
# ------------------------------------------------------------------
def official_cmean(scores, margin: float) -> float:
    """Official Chopin: clamp to mean ± margin, re-average."""
    if not scores:
        return None
    raw = np.mean(scores)
    corrected = [min(max(s, raw - margin), raw + margin) for s in scores]
    return round(np.mean(corrected), 2)

def olympic_mean(scores) -> float:
    """Olympic diving style: drop highest & lowest, average the rest."""
    if len(scores) < 3:
        return round(np.mean(scores), 2) if scores else None
    return round(np.mean(sorted(scores)[1:-1]), 2)

def median_score(scores) -> float:
    """Ordinary median of the juror scores."""
    if not scores:
        return None
    return round(float(np.median(scores)), 2)

def iqr_clamped_mean(scores) -> float:
    """Clamp to the contestant's own [Q1, Q3], then average (IQR Winsorization)."""
    if len(scores) < 4:
        return round(np.mean(scores), 2) if scores else None
    q1 = np.percentile(scores, 25)
    q3 = np.percentile(scores, 75)
    clamped = [min(max(s, q1), q3) for s in scores]
    return round(np.mean(clamped), 2)

def juror_z_scores(grades: pd.DataFrame) -> pd.Series:
    """
    JST: standardize each juror across the stage (z = (grade - juror mean) / juror std),
    then average a pianist's available z-scores.  Removes each juror's own
    harshness/generosity and spread.  Jurors with <2 grades or zero spread are skipped.
    Note: the z-scores are relative to this stage's cohort only.
    """
    std = grades.std(ddof=0).where(grades.count() >= 2).replace(0, np.nan)
    z = (grades - grades.mean()) / std
    return z.mean(axis=1, skipna=True).round(3)

# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------
def load_stage(sheet_name: str, margin: float) -> pd.DataFrame:
    wb = openpyxl.load_workbook(EXCEL_PATH)
    ws = wb[sheet_name]
    headers = [c.value for c in ws[1]]
    j_idx = {j: headers.index(j) for j in JURORS if j in headers}

    records = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        rec = {'No': int(row[0]), 'Pianist': row[1]}
        for j, idx in j_idx.items():
            rec[j] = float(row[idx]) if row[idx] is not None else np.nan
        records.append(rec)

    raw = pd.DataFrame(records).set_index('No')
    grades = raw[[j for j in JURORS if j in raw.columns]]      # NaN = excluded grade
    juror_z = juror_z_scores(grades)

    rows = []
    for no in raw.index:
        scores = grades.loc[no].dropna().tolist()
        rows.append({
            'No'       : no,
            'Pianist'  : raw.loc[no, 'Pianist'],
            'official' : official_cmean(scores, margin),
            'olympic'  : olympic_mean(scores),
            'median'   : median_score(scores),
            'iqr'      : iqr_clamped_mean(scores),
            'juror_z'  : juror_z.loc[no],
            'n'        : len(scores)
        })
    return pd.DataFrame(rows).set_index('No')

# ------------------------------------------------------------------
# Cumulative scores across stages
# ------------------------------------------------------------------
def cumulative(stage_dfs, weights, cohort_index) -> dict:
    """
    Weighted sum of per-stage scores for every method.
    stage_dfs : stage DataFrames, earliest first
    weights   : matching weights, e.g. [0.3, 0.7]
    returns   : {method: Series indexed by pianist No}
    """
    return {
        m: sum(w * df.loc[cohort_index, m] for w, df in zip(weights, stage_dfs))
               .round(METHODS[m][2])
        for m in METHODS
    }

# ------------------------------------------------------------------
# Comparison table (all methods vs the official reference)
# ------------------------------------------------------------------
def make_comparison(scores: dict, pianist_map: pd.Series, n_advance: int, title: str):
    """
    scores : {method: Series of scores indexed by No}; first key = official.
    Order:
      1. Official top-N (official rank order)
      2. Extra people who enter under each alternative, in METHODS order
    """
    ref, alts = list(scores)[0], list(scores)[1:]
    tops = {m: list(s.sort_values(ascending=False).head(n_advance).index)
            for m, s in scores.items()}

    ordered = tops[ref][:]
    for m in alts:
        for no in tops[m]:
            if no not in ordered:
                ordered.append(no)

    width = 24 + 10 * len(scores) + 50
    print("=" * 50 ) # width)
    print(title)
    print("=" * 50 ) # width)
    cols = "".join(f"{m:>10}" for m in scores)
    print(f"{'ord':>3} {'No':>3} {'Pianist':<24}{cols}  status")
    print("-" * 50 ) # width)

    for i, no in enumerate(ordered, 1):
        status = "+".join(METHODS[m][0] for m in scores if no in tops[m])
        in_alts = [m for m in alts if no in tops[m]]

        if no in tops[ref] and not in_alts:
            status += "  ← would drop under all alternatives"
        elif no not in tops[ref]:
            status += f"  ← would enter under {' & '.join(METHODS[m][1] for m in in_alts)}"

        vals = "".join(f"{scores[m][no]:10.{METHODS[m][2]}f}" for m in scores)
        print(f"{i:3d} {no:3d} {pianist_map[no]:<24}{vals}  {status}")

    # Summary of differences vs the official cut
    print()
    for m in alts:
        drop  = [pianist_map[n] for n in tops[ref] if n not in tops[m]]
        enter = [pianist_map[n] for n in tops[m] if n not in tops[ref]]
        print(f"{METHODS[m][1]:8} – DROP : {drop}")
        print(f"{METHODS[m][1]:8} – ENTER: {enter}")
    print()

# ------------------------------------------------------------------
# Final ranking: cumulative score over all four stages (all 11 finalists)
# ------------------------------------------------------------------
def make_final_ranking(df4: pd.DataFrame, cum: dict, title: str):
    """Rank the finalists by cumulative score under every method."""
    width = 24 + 10 * len(cum) + 25
    print("=" * 50 ) # width)
    print(title)
    print("=" * 50 ) # width)

    ref = list(cum)[0]
    order = cum[ref].sort_values(ascending=False).index.tolist()

    cols = "".join(f"{m:>10}" for m in cum)
    print(f"{'ord':>3} {'No':>3} {'Pianist':<24}{cols}   {'Final-only OFF':>14}")
    print("-" * 50 ) # width)
    for i, no in enumerate(order, 1):
        vals = "".join(f"{cum[m][no]:10.{METHODS[m][2]}f}" for m in cum)
        print(f"{i:3d} {no:3d} {df4.loc[no, 'Pianist']:<24}{vals}   "
              f"{df4.loc[no, ref]:14.2f}")

    # method='min': tied scores share the best rank (default 'average' + int() mislabels ties)
    print("\nRank under each method (1 = highest; ties share a rank):")
    ranks = pd.DataFrame({'Pianist': df4['Pianist']})
    for m, (flag, _, _) in METHODS.items():
        ranks[flag] = cum[m].rank(ascending=False, method='min').astype(int)
    first_flag = METHODS[ref][0]
    print(ranks.sort_values(first_flag).to_string())
    print()

# ------------------------------------------------------------------
# Weighting-scheme comparison (illustrates importance of stage weights)
# ------------------------------------------------------------------
def make_weighting_comparison(df1, df2, df3, df4, method='official'):
    """
    Show how the final ranking of the 11 finalists changes under four
    different stage-weight schemes, using one scoring method (default =
    official CMEAN).
    """
    finalists = df4.index
    schemes = {
        'Official\n10/20/35/35': (0.10, 0.20, 0.35, 0.35),
        'Equal\n25/25/25/25':   (0.25, 0.25, 0.25, 0.25),
        'Final-only\n0/0/0/100': (0.00, 0.00, 0.00, 1.00),
        'Late-heavy\n5/15/30/50': (0.05, 0.15, 0.30, 0.50),
    }

    # Compute cumulative score under every scheme
    scores = {}
    ranks  = {}
    for name, w in schemes.items():
        s = (w[0]*df1.loc[finalists, method] +
             w[1]*df2.loc[finalists, method] +
             w[2]*df3.loc[finalists, method] +
             w[3]*df4.loc[finalists, method]).round(2)
        scores[name] = s
        ranks[name]  = s.rank(ascending=False, method='min').astype(int)

    # Order rows by the official weighting
    order = scores['Official\n10/20/35/35'].sort_values(ascending=False).index

    # ----- Print the table -----
    print("=" * 50)
    print(f"FINAL RANKING UNDER DIFFERENT STAGE WEIGHTS  (method = {method})")
    print("=" * 50)

    header = f"{'Rank':<5} {'Pianist':<22}"
    for name in schemes:
        header += f" {name:^18}"
    print(header)
    print("-" * 50)

    for i, no in enumerate(order, 1):
        row = f"{i:<5} {df4.loc[no, 'Pianist']:<22}"
        for name in schemes:
            sc = scores[name][no]
            rk = ranks[name][no]
            row += f" {sc:6.2f} ({rk:2d})     "
        print(row)

    # ----- Rank-change summary -----
    print("\nRank changes relative to Official 10/20/35/35:")
    off_rank = ranks['Official\n10/20/35/35']
    for name in list(schemes)[1:]:
        changed = (ranks[name] != off_rank).sum()
        print(f"  {name.replace(chr(10), ' '):<20}: {changed} of 11 finalists change position")
    print()

# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    df1 = load_stage('Stage 1', margin=3)
    df2 = load_stage('Stage 2', margin=2)
    df3 = load_stage('Stage 3', margin=2)
    df4 = load_stage('Final (Stage 4)', margin=2)

    # ----- Stage 1 → Stage 2 (pure Stage-1, top 40) -----
    make_comparison(
        scores={m: df1[m] for m in METHODS},
        pianist_map=df1['Pianist'], n_advance=40,
        title="STAGE 1 → STAGE 2   (pure Stage-1 score, advance 40)"
    )

    # ----- Stage 2 → Stage 3 (0.3×S1 + 0.7×S2, top 20) -----
    make_comparison(
        scores=cumulative([df1, df2], [0.3, 0.7], df2.index),
        pianist_map=df2['Pianist'], n_advance=20,
        title="STAGE 2 → STAGE 3   (0.3×S1 + 0.7×S2, advance 20)"
    )

    # ----- Stage 3 → Final (0.1×S1 + 0.2×S2 + 0.7×S3, top 11) -----
    make_comparison(
        scores=cumulative([df1, df2, df3], [0.1, 0.2, 0.7], df3.index),
        pianist_map=df3['Pianist'], n_advance=11,
        title="STAGE 3 → FINAL   (0.1×S1 + 0.2×S2 + 0.7×S3, advance 11)"
    )

    # ----- Final result: cumulative over all four stages -----
    cum = cumulative([df1, df2, df3, df4], FINAL_WEIGHTS, df4.index)
    make_final_ranking(
        df4, cum,
        "FINAL RESULT – cumulative score (10/20/35/35) of the 11 finalists under each method"
    )

    # ----- Illustrate the effect of different stage weights -----
    make_weighting_comparison(df1, df2, df3, df4, method='official')

    # Optional: also show the same weight sensitivity under JST
    # make_weighting_comparison(df1, df2, df3, df4, method='juror_z')

if __name__ == "__main__":
    main()