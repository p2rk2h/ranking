#!/usr/bin/env python3
"""
Convert the 2025 Chopin Competition raw jury scores (data.json)
into a multi-sheet Excel workbook.

Fetches the latest data.json directly from:
https://github.com/jacbz/chopincompetition2025

debugging and improvement by Gemini, Grok, and Claude.
"""

import json
from pathlib import Path

import pandas as pd
import requests
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils.dataframe import dataframe_to_rows

# ---------- Configuration ----------
JSON_URL = "https://raw.githubusercontent.com/jacbz/chopincompetition2025/main/data.json"
OUTPUT_XLSX = "Chopin_2025_Raw_Jury_Scores.xlsx"

# ---------- Load data from GitHub ----------
print(f"Fetching data from:\n  {JSON_URL}")
resp = requests.get(JSON_URL, timeout=30)
resp.raise_for_status()
data = resp.json()
print(f"Loaded {len(data)} pianists")

# Collect all unique juror codes across the entire competition
all_jurors = set()
for pianist in data:
    for stage_key in ["stage1", "stage2", "stage3", "stage4"]:
        stage = pianist.get(stage_key)
        if stage and isinstance(stage, dict) and "scores" in stage:
            all_jurors.update(stage["scores"].keys())

all_jurors = sorted(all_jurors)
print(f"Found {len(all_jurors)} jurors: {all_jurors}")

# ---------- Helper ----------
def build_stage_df(stage_key: str) -> pd.DataFrame | None:
    rows = []

    for p in data:
        stage = p.get(stage_key)
        if not stage or not isinstance(stage, dict) or "scores" not in stage:
            continue  # pianist did not play this stage

        row = {
            "No": p.get("no"),
            "Pianist": p.get("name"),
            "Country": ", ".join(p.get("country", [])),
            "Piano": p.get("piano"),
            "cmean": stage.get("cmean"),
            "mean": stage.get("mean"),
        }

        scores = stage.get("scores", {})
        for juror in all_jurors:
            row[juror] = scores.get(juror)

        rows.append(row)

    if not rows:
        return None

    df = pd.DataFrame(rows)
    base_cols = ["No", "Pianist", "Country", "Piano", "cmean", "mean"]
    df = df[base_cols + all_jurors]
    df = df.sort_values("No").reset_index(drop=True)
    return df

# ---------- Create Excel workbook ----------
wb = Workbook()
wb.remove(wb.active)  # remove default empty sheet

stages = [
    ("stage1", "Stage 1"),
    ("stage2", "Stage 2"),
    ("stage3", "Stage 3"),
    ("stage4", "Final (Stage 4)"),
]

header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
header_font = Font(bold=True, color="FFFFFF")
thin_border = Border(
    left=Side(style="thin"),
    right=Side(style="thin"),
    top=Side(style="thin"),
    bottom=Side(style="thin"),
)

for stage_key, sheet_name in stages:
    df = build_stage_df(stage_key)

    if df is None or df.empty:
        print(f"No data for {sheet_name}")
        continue

    ws = wb.create_sheet(title=sheet_name)

    for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), 1):
        for c_idx, value in enumerate(row, 1):
            cell = ws.cell(row=r_idx, column=c_idx, value=value)
            cell.border = thin_border
            cell.alignment = Alignment(horizontal="center", vertical="center")

            if r_idx == 1:  # header
                cell.fill = header_fill
                cell.font = header_font

    # Column widths
    ws.column_dimensions["A"].width = 6
    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 16
    ws.column_dimensions["D"].width = 12
    ws.column_dimensions["E"].width = 8
    ws.column_dimensions["F"].width = 8
    for col_idx in range(7, 7 + len(all_jurors)):
        ws.column_dimensions[chr(64 + col_idx)].width = 6

    print(f"✓ Created sheet: {sheet_name} ({len(df)} pianists)")

# ---------- Save ----------
wb.save(OUTPUT_XLSX)
print(f"\nSuccessfully saved → {OUTPUT_XLSX}")