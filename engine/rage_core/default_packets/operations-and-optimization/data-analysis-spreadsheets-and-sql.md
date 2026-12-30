---
id: operations-and-optimization/data-analysis-spreadsheets-and-sql
title: Data Analysis, Spreadsheets, CSVs & Local SQL (DuckDB/Pandas)
domain: operations-and-optimization
category: data
summary: Inspect, clean, join, aggregate, and audit local CSV, Excel (.xlsx), JSON, Parquet, or log datasets accurately using Pandas and DuckDB inside Python — never manually eyeballing rows.
verbs: [analyze, summarize, aggregate, clean, join, filter, query, audit, parse, pivot, chart, count, compare]
nouns: [csv, excel, xlsx, spreadsheet, dataframe, pandas, duckdb, dataset, table, rows, columns, average, median, percentile, outlier, histogram, regression, correlation, log, jsonl, parquet, report, metrics, stats, statistics]
anti_nouns: [torque, beam, scripture, theology]
tools: [python_solver, workspace_files]
thinking_level: medium
max_tokens: 12288
context_pullers: [workspace_overview]
version: 1
---

## Core Data Analysis Mental Model
1. **Inspect schema, row count, nulls, duplicates, and data types FIRST** (`df.info()`, `df.describe()`, null counts, duplicate keys) before computing any headline metric.
2. **Never count or sum rows by hand.** Load files directly in `qwen-tool solve` via `pandas` (`pd.read_csv`, `pd.read_excel`) or `duckdb.sql(...)` — even multi-million-row CSVs/Parquets run in milliseconds.
3. **Watch classic data traps:**
   - Mean vs. median on skewed distributions (always report both + p10/p90 or IQR!)
   - Duplicate joins silently inflating sums (verify row counts before and after every join!)
   - String-formatted currencies/dates (`"$1,234.50"`, mixed date formats)
   - Survivorship / selection bias and denominator mismatches.
4. Show the exact computed numbers, sample sizes ($n$), and any anomalies/dropped rows transparently.
