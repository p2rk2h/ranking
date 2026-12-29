#!/usr/bin/env python3
"""
Streamlined multi-stage manipulation check, 2025 Chopin data.

Fixes the undefined Stage-1 helpers from the original script,
removes full DataFrame copies inside the inner loops, trims
coalition work to the final decisions by default, and prints
a concise essay-ready summary.
debugging and improvement by Gemini, Grok, and Claude.

Usage:  python manipulate_gc.py
"""
from __future__ import annotations

import numpy as np
import openpyxl
import pandas as pd

EXCEL_PATH = "Chopin_2025_Raw_Jury_Scores.xlsx"
META_COLS = {"No", "Pianist", "Country", "Piano", "cmean", "mean"}
SHEETS = ["Stage 1", "Stage 2", "Stage 3", "Final (Stage 4)"]
MARGINS = [3, 2, 2, 2]

LABEL = {
    "official": "CMEAN",
    "olympic": "Olympic",
    "median": "Median",
    "iqr": "IQR",
    "juror_z": "JST",
}
METHODS = ["official", "olympic", "median", "iqr", "juror_z"]
ROW_METHODS = ["official", "olympic", "median", "iqr"]

UP_VALUE, DOWN_VALUE = 25.0, 8.0
COALITION_SIZES = (1, 3)
COALITION_DECISIONS = {"D4 Final podium", "D5 Final winner"}
COALITION_SAMPLES = 20
SEED = 20261227

DECISIONS = [
    ("D1 S1->S2 top 40", 0, [1.0], 40, 10),
    ("D2 S2->S3 top 20", 1, [0.3, 0.7], 20, 10),
    ("D3 S3->Final top 11", 2, [0.1, 0.2, 0.7], 11, 10),
    ("D4 Final podium", 3, [0.1, 0.2, 0.35, 0.35], 3, 5),
    ("D5 Final winner", 3, [0.1, 0.2, 0.35, 0.35], 1, 3),
]


def official_cmean(scores: list[float], margin: float) -> float:
    raw = float(np.mean(scores))
    clamped = [min(max(s, raw - margin), raw + margin) for s in scores]
    return round(float(np.mean(clamped)), 2)


def olympic_mean(scores: list[float]) -> float:
    if len(scores) < 3:
        return round(float(np.mean(scores)), 2)
    return round(float(np.mean(sorted(scores)[1:-1])), 2)


def median_score(scores: list[float]) -> float:
    return round(float(np.median(scores)), 2)


def iqr_clamped_mean(scores: list[float]) -> float:
    if len(scores) < 4:
        return round(float(np.mean(scores)), 2)
    q1, q3 = np.percentile(scores, [25, 75])
    clamped = [min(max(s, q1), q3) for s in scores]
    return round(float(np.mean(clamped)), 2)


def juror_z_scores(grades: pd.DataFrame) -> pd.Series:
    counts = grades.count()
    stds = grades.std(ddof=0).where(counts >= 2).replace(0.0, np.nan)
    z = (grades - grades.mean()) / stds
    return z.mean(axis=1, skipna=True).round(3)


def row_score(method: str, scores: list[float], margin: float) -> float:
    if method == "official":
        return official_cmean(scores, margin)
    if method == "olympic":
        return olympic_mean(scores)
    if method == "median":
        return median_score(scores)
    if method == "iqr":
        return iqr_clamped_mean(scores)
    raise ValueError(f"Unknown row method: {method}")


def score_round(method: str, grades: pd.DataFrame, margin: float) -> pd.Series:
    if method == "juror_z":
        return juror_z_scores(grades)
    margin_f = float(margin)
    vals = grades.to_numpy(dtype=float)
    index = grades.index
    out = {}
    for i, no in enumerate(index):
        row = vals[i]
        scores = row[~np.isnan(row)].tolist()
        out[no] = row_score(method, scores, margin_f) if scores else np.nan
    return pd.Series(out, index=index, dtype=float)


def decimals(method: str) -> int:
    return 3 if method == "juror_z" else 2


class Contest:
    def __init__(self, excel_path: str = EXCEL_PATH) -> None:
        wb = openpyxl.load_workbook(excel_path, data_only=True)
        self.G: list[pd.DataFrame] = []
        self.arrays: list[np.ndarray] = []
        self.col_pos: list[dict[str, int]] = []
        self.row_pos: list[dict[int, int]] = []
        self.names: dict[int, str] = {}
        self.jurors: list[str] | None = None

        for sh in SHEETS:
            ws = wb[sh]
            header = [c.value for c in ws[1]]
            jur = [h for h in header if h is not None and h not in META_COLS]
            if self.jurors is None:
                self.jurors = jur
            elif jur != self.jurors:
                raise ValueError(f"Juror columns in '{sh}' differ from Stage 1")

            j_idx = [header.index(j) for j in self.jurors]
            ids: list[int] = []
            matrix: list[list[float]] = []
            for r in ws.iter_rows(min_row=2, values_only=True):
                if r[0] is None:
                    continue
                pid = int(r[0])
                ids.append(pid)
                self.names[pid] = str(r[1]) if r[1] is not None else str(pid)
                matrix.append(
                    [float(r[i]) if r[i] is not None else np.nan for i in j_idx]
                )

            df = pd.DataFrame(matrix, index=ids, columns=self.jurors, dtype=float)
            self.G.append(df)
            self.arrays.append(df.to_numpy(dtype=float))
            self.col_pos.append({j: k for k, j in enumerate(self.jurors)})
            self.row_pos.append({pid: k for k, pid in enumerate(ids)})

        assert self.jurors is not None
        # cohort_pos[d][s]: row positions, in round s, of the pianists who play decision d's round.
        # Rounds are sorted differently, so earlier rounds MUST be aligned by pianist number.
        self.cohort_pos = [
            [np.array([self.row_pos[s][p] for p in self.G[d].index]) for s in range(d + 1)]
            for d in range(len(SHEETS))
        ]
        self.base = {
            m: [score_round(m, self.G[s], MARGINS[s]) for s in range(len(SHEETS))]
            for m in METHODS
        }
        self.base_arrays = {
            m: [self.base[m][s].to_numpy(dtype=float).copy() for s in range(len(SHEETS))]
            for m in METHODS
        }

    def stage_scores_after(
        self,
        method: str,
        stage_arrays: list[np.ndarray],
        assigns: dict[int, list[tuple[int, str, float]]],
    ) -> list[np.ndarray]:
        out = [arr.copy() for arr in stage_arrays]
        margin_map = MARGINS
        for s, items in assigns.items():
            if not items:
                continue
            arr = self.arrays[s].copy()
            rpos = self.row_pos[s]
            cpos = self.col_pos[s]
            touched_rows: set[int] = set()
            for pid, juror, val in items:
                if pid in rpos and juror in cpos:
                    ri = rpos[pid]
                    arr[ri, cpos[juror]] = val
                    touched_rows.add(ri)

            if method == "juror_z":
                df_mod = pd.DataFrame(arr, index=self.G[s].index, columns=self.jurors)
                out[s] = juror_z_scores(df_mod).to_numpy(dtype=float)
            else:
                margin = float(margin_map[s])
                sc = out[s]
                for ri in touched_rows:
                    row = arr[ri]
                    scores = row[~np.isnan(row)].tolist()
                    sc[ri] = row_score(method, scores, margin) if scores else np.nan
        return out

    def cumulative_arr(
        self,
        method: str,
        d: int,
        weights: list[float],
        stage_arrays: list[np.ndarray],
        rounded: bool = True,
    ) -> pd.Series:
        cohort_len = len(self.G[d].index)
        tot = np.zeros(cohort_len, dtype=float)
        for s, w in enumerate(weights):
            tot = tot + w * stage_arrays[s][self.cohort_pos[d][s]]
        ser = pd.Series(tot, index=self.G[d].index, dtype=float)
        return ser.round(decimals(method)) if rounded else ser

    def marks(
        self,
        target: int,
        jurors: list[str] | tuple[str, ...],
        stages: list[int],
        value: float,
    ) -> dict[int, list[tuple[int, str, float]]]:
        out: dict[int, list[tuple[int, str, float]]] = {}
        for s in stages:
            rpos = self.row_pos[s]
            cpos = self.col_pos[s]
            if target not in rpos:
                out[s] = []
                continue
            ri = rpos[target]
            row = self.arrays[s][ri]
            out[s] = [
                (target, j, value)
                for j in jurors
                if j in cpos and not np.isnan(row[cpos[j]])
            ]
        return out


def stage1_robustness_table(C: Contest, n_targets: int = 10) -> pd.DataFrame:
    grades = C.G[0]
    arr0 = C.arrays[0]
    jurors = C.jurors or []
    cut = 40
    rows: dict[str, dict[str, float]] = {}

    for method in METHODS:
        base = C.base[method][0]
        order = base.sort_values(ascending=False, kind="stable").index.tolist()
        wins = trials = 0

        sides = [
            ("up", order[cut : min(len(order), cut + n_targets)], UP_VALUE),
            ("down", order[max(0, cut - n_targets) : cut], DOWN_VALUE),
        ]
        for attack, targets, value in sides:
            for t in targets:
                ri = C.row_pos[0][t]
                avail = [j for j in jurors if not np.isnan(arr0[ri, C.col_pos[0][j]])]
                for j in avail:
                    sc = pd.Series(
                        C.stage_scores_after(method, [C.base_arrays[method][0]], {0: [(t, j, value)]})[0],
                        index=grades.index,
                    )
                    better = int((sc.drop(t) > sc[t]).sum())
                    success = (better < cut) if attack == "up" else (better >= cut)
                    wins += int(success)
                    trials += 1

        avg_flip = 100.0 * wins / max(trials, 1)
        sd = float(base.std(ddof=1))
        shifts: list[float] = []
        if sd > 0:
            for no in grades.index[::3]:
                ri = C.row_pos[0][no]
                for j in jurors:
                    ci = C.col_pos[0][j]
                    if np.isnan(arr0[ri, ci]):
                        continue
                    for value in (UP_VALUE, DOWN_VALUE):
                        new_val = C.stage_scores_after(
                            method, [C.base_arrays[method][0]], {0: [(no, j, value)]}
                        )[0][ri]
                        shifts.append(abs(new_val - float(base[no])) / sd)
        mean_shift = float(np.mean(shifts)) if shifts else np.nan
        rows[method] = {
            "Avg. single-juror flip (%)": round(avg_flip, 1),
            "Mean shift (SD)": round(mean_shift, 3),
        }

    df = pd.DataFrame(rows).T
    norm = df.copy()
    for col in norm.columns:
        mn, mx = norm[col].min(), norm[col].max()
        norm[col] = (norm[col] - mn) / (mx - mn) if mx > mn else 0.0
    df["Robustness score"] = ((norm.iloc[:, 0] + norm.iloc[:, 1]) / 2.0).round(3)
    df["Rank"] = df["Robustness score"].rank(method="min").astype(int)
    return df.sort_values("Robustness score").rename(index=LABEL)


def decision_flip_rates(
    C: Contest,
    name: str,
    method: str,
    d: int,
    weights: list[float],
    cut: int,
    n_targets: int,
    k: int,
    rng: np.random.Generator,
) -> dict[tuple[str, str], float]:
    base_arrs = C.base_arrays[method][: d + 1]
    cum0 = C.cumulative_arr(method, d, weights, base_arrs)
    order = cum0.sort_values(ascending=False, kind="stable").index.tolist()
    scopes = (
        {"this stage only": [d]}
        if d == 0
        else {"this stage only": [d], "all stages so far": list(range(d + 1))}
    )
    sides = {
        "up": (order[cut : min(len(order), cut + n_targets)], UP_VALUE),
        "down": (order[max(0, cut - n_targets) : cut], DOWN_VALUE),
    }
    jurors = C.jurors or []
    out: dict[tuple[str, str], float] = {}

    for scope, stages in scopes.items():
        for attack, (targets, value) in sides.items():
            wins = trials = 0
            for t in targets:
                ri = C.row_pos[d][t]
                avail = [j for j in jurors if not np.isnan(C.arrays[d][ri, C.col_pos[d][j]])]
                if not avail:
                    continue
                if k == 1:
                    coalitions = [(j,) for j in avail]
                else:
                    if name not in COALITION_DECISIONS:
                        continue
                    size = min(k, len(avail))
                    coalitions = [
                        tuple(rng.choice(avail, size, replace=False))
                        for _ in range(COALITION_SAMPLES)
                    ]
                for c in coalitions:
                    ss = C.stage_scores_after(method, base_arrs, C.marks(t, c, stages, value))
                    cum = C.cumulative_arr(method, d, weights, ss)
                    better = int((cum.drop(t) > cum[t]).sum())
                    wins += int((better < cut) if attack == "up" else (better >= cut))
                    trials += 1
            if trials > 0:
                out[(scope, attack)] = 100.0 * wins / trials
    return out


def run_part_a(C: Contest, k: int) -> pd.DataFrame:
    rows: dict[tuple[str, str], dict[str, float]] = {}
    for i, method in enumerate(METHODS):
        rng = np.random.default_rng(SEED + i + 100 * k)
        for name, d, weights, cut, n_t in DECISIONS:
            res = decision_flip_rates(C, name, method, d, weights, cut, n_t, k, rng)
            for scope in ("this stage only", "all stages so far"):
                if (scope, "up") in res and (scope, "down") in res:
                    avg = (res[(scope, "up")] + res[(scope, "down")]) / 2.0
                    rows.setdefault((name, scope), {})[method] = avg
    t = pd.DataFrame(rows).T
    cols = [m for m in METHODS if m in t.columns]
    t = t[cols]
    t.index = pd.MultiIndex.from_tuples(t.index, names=["decision", "scope"])
    return t


def uplift(table: pd.DataFrame) -> pd.DataFrame:
    out: dict[str, pd.Series] = {}
    for name, d, *_ in DECISIONS:
        if d == 0:
            continue
        if (name, "all stages so far") in table.index and (name, "this stage only") in table.index:
            out[name] = table.loc[(name, "all stages so far")] - table.loc[(name, "this stage only")]
    return pd.DataFrame(out).T


def jurors_to_flip_winner(
    C: Contest, method: str, stages: list[int]
) -> tuple[int | None, float, int, int]:
    d = 3
    weights = DECISIONS[3][2]
    base_arrs = C.base_arrays[method]
    cum0 = C.cumulative_arr(method, d, weights, base_arrs)
    order = cum0.sort_values(ascending=False, kind="stable").index.tolist()
    winner, runner_up = order[0], order[1]
    lead = float(cum0[winner] - cum0[runner_up])

    chosen: list[str] = []
    assigns: dict[int, list[tuple[int, str, float]]] = {s: [] for s in stages}
    remaining = list(C.jurors or [])

    def merge_attack(juror: str) -> dict[int, list[tuple[int, str, float]]]:
        a = C.marks(runner_up, [juror], stages, UP_VALUE)
        b = C.marks(winner, [juror], stages, DOWN_VALUE)
        return {s: assigns[s] + a[s] + b[s] for s in stages}

    for step in range(1, len(remaining) + 1):
        best_j, best_gap = None, None
        for j in remaining:
            ss = C.stage_scores_after(method, base_arrs, merge_attack(j))
            cum = C.cumulative_arr(method, d, weights, ss, rounded=False)
            gap = float(cum[winner] - cum[runner_up])
            if best_gap is None or gap < best_gap:
                best_j, best_gap = j, gap
        if best_j is None:
            break
        assigns = merge_attack(best_j)
        chosen.append(best_j)
        remaining.remove(best_j)
        ss = C.stage_scores_after(method, base_arrs, assigns)
        cum = C.cumulative_arr(method, d, weights, ss, rounded=True)
        if cum[runner_up] > cum[winner]:
            return step, lead, winner, runner_up
    return None, lead, winner, runner_up


def run_part_b(C: Contest) -> tuple[pd.DataFrame, pd.Series, tuple[str, str]]:
    scopes = {"Final only": [3], "Stages 3-4": [2, 3], "All stages": [0, 1, 2, 3]}
    rows: dict[str, dict[str, float]] = {}
    leads: dict[str, float] = {}
    last_pair = ("", "")
    for method in METHODS:
        for scope, stages in scopes.items():
            n, lead, w, r = jurors_to_flip_winner(C, method, stages)
            rows.setdefault(scope, {})[method] = n  #  float(n) if n is not None else np.nan
            leads[method] = lead
            last_pair = (C.names[w], C.names[r])
    return pd.DataFrame(rows).T[METHODS].astype( "Int64" ), pd.Series(leads), last_pair


def main() -> None:
    contest = Contest()
    juror_cap = len(contest.jurors or [])

    print("1. STAGE 1 BASELINE (single juror)")
    print(stage1_robustness_table(contest).to_string())
    print()

    t1 = run_part_a(contest, k=1)
    allst = t1.xs("all stages so far", level="scope", drop_level=True)
    d1 = t1.xs("this stage only", level="scope").loc[[DECISIONS[0][0]]]
    mean_rate = pd.concat([d1, allst]).mean()
    up = uplift(t1)
    mean_up = up.mean()

    print("2. MULTI-STAGE UPLIFT (single juror, average extra flip points)")
    for m, v in mean_up.sort_values().items():
        print(f"  {LABEL[m]:8s}: {v:+.1f} pts  (overall flip avg: {mean_rate[m]:.1f}%)")
    if not up.empty:
        big = up.stack().idxmax()
        print(f"  Largest jump: {LABEL[big[1]]} at '{big[0]}' ({up.loc[big]:+.1f} pts)")
    print()

    b, leads, (winner_name, runner_name) = run_part_b(contest)
    na_label = f">{juror_cap}"
    print(f"3. WINNER REVERSAL (greedy jurors to flip {winner_name} vs {runner_name})")
    print(b.rename(columns=LABEL).to_string(na_rep = "-" ))  #  =na_label))
    print("  Leads: " + ", ".join(f"{LABEL[m]} {leads[m]:.3f}" for m in METHODS))
    print()

    if 3 in COALITION_SIZES:
        t3 = run_part_a(contest, k=3)
        if not t3.empty:
            print("4. COALITION CHECK (k=3, D4/D5 only)")
            print(t3.rename(columns=LABEL).round(0).astype(int).to_string())


if __name__ == "__main__":
    main()