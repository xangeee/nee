"""Extract the Earth Engine predictors of data/data_integrated_cropland.csv.

For every row (tower-day: id, year, month, day, longitude, latitude) of the training
table, the predictors are sampled again from Earth Engine with the same code as the
inference API, so that the training data and the API inputs come from the same, current
version of the Earth Engine collections.

    python -m feature_extraction.extract_features --key path/to/service-account.json
    python -m feature_extraction.extract_features --key ... --limit 200       # quick test
    python -m feature_extraction.extract_features --assemble-only            # rebuild the table

Steps
1. The rows are sorted by `id` and split into batches of at most 5000 rows: one Earth
   Engine request (getInfo) returns at most 5000 features.
2. Every source (ERA5-Land, GLDAS, MODIS LST, MODIS PAR, Sentinel-1, Sentinel-2, SRTM
   elevation) is requested batch by batch. Each batch is saved to
   <run-dir>/raw/<source>/batch_NNNN.csv as soon as it arrives, so an interrupted run
   continues where it stopped. Rate-limit errors are retried with a growing wait; a
   batch that times out or exceeds the memory limit is split in two (down to
   --min-batch rows) and the parts are concatenated. The source's next batches are
   then sent directly in equal pieces of at most half the smallest size that failed.
3. The batches are concatenated per source and the sources are merged on `id`
   (one row per tower-day, checked).
4. -9999 (no image) -> NaN, as in the training table; the Sentinel-2 indices are
   computed with the API's calculate_indices.
5. The extracted columns replace the old ones in a copy of the training table; all
   other columns (identifiers, FLUXNET fluxes and QC, IGBP) are kept. `Elevation` (the
   tower elevation from the site metadata) is replaced by the SRTM elevation, which is
   what the API uses. `total_precipitation` becomes the daily precipitation total (m)
   instead of the daily mean of ERA5-Land's running total.
6. <run-dir>/comparison.csv compares every extracted column with the training table.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .sources import SOURCES, Source, fetch
from .vegetation_indices import calculate_indices

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "data_integrated_cropland.csv"
MAX_BATCH = 5000          # elements returned by one Earth Engine collection request
KEYS = ["id", "year", "month", "day", "longitude", "latitude"]
FILL_VALUE = -9999
S2_BANDS = SOURCES["sentinel2"].bands
# Extracted columns whose definition differs from the original training table's: their
# comparison shows the change of definition, not a change of the Earth Engine data.
REDEFINED = {"total_precipitation": "daily total (sum of total_precipitation_hourly)"}

# Errors solved by sending fewer rows at once, and errors worth retrying unchanged
SPLIT_ERRORS = ("computation timed out", "memory limit", "too many elements", "5000 elements",
                "request payload size", "request size")
RETRY_ERRORS = ("too many concurrent", "rate limit", "quota", "429", "500", "502", "503", "504",
                "internal error", "deadline", "connection", "temporarily", "unavailable", "reset by peer")


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ----------------------------------------------------------------------------- fetching
def fetch_rows(source: Source, rows: pd.DataFrame, *, fetcher, min_batch: int, max_retries: int,
               wait: float, too_heavy: list[int] | None = None) -> pd.DataFrame:
    """Fetch one batch; retry transient errors, split the batch on timeouts / memory errors.
    The sizes of the requests that were split are appended to `too_heavy`."""
    for attempt in range(max_retries + 1):
        try:
            return fetcher(source, rows)
        except Exception as e:  # earthengine raises ee.EEException; network errors vary
            msg = str(e).lower()
            if any(s in msg for s in SPLIT_ERRORS) and len(rows) > min_batch:
                half = len(rows) // 2
                if too_heavy is not None:
                    too_heavy.append(len(rows))
                log(f"  {source.name}: {len(rows)} rows too heavy ({str(e)[:120]}); splitting in two")
                parts = [fetch_rows(source, part, fetcher=fetcher, min_batch=min_batch,
                                    max_retries=max_retries, wait=wait, too_heavy=too_heavy)
                         for part in (rows.iloc[:half], rows.iloc[half:])]
                return pd.concat(parts, ignore_index=True)
            if attempt < max_retries and (any(s in msg for s in RETRY_ERRORS + SPLIT_ERRORS)):
                pause = wait * 2 ** attempt
                log(f"  {source.name}: {str(e)[:160]} -> retry {attempt + 1}/{max_retries} in {pause:.0f} s")
                time.sleep(pause)
                continue
            raise
    raise RuntimeError("unreachable")   


def fetch_all(rows: pd.DataFrame, sources: list[Source], raw_dir: Path, *, batch_size: int, fetcher,
              min_batch: int, max_retries: int, wait: float) -> None:
    batches = [rows.iloc[i:i + batch_size] for i in range(0, len(rows), batch_size)]
    for source in sources:
        out_dir = raw_dir / source.name
        out_dir.mkdir(parents=True, exist_ok=True)
        # Largest request size for this source. When a request had to be split, the next
        # batches are sent directly in pieces of at most half the smallest size that failed,
        # instead of failing again at the larger sizes first. A batch is cut into equal
        # pieces (no small remainder), and the pieces are concatenated, so a saved batch is
        # always whole.
        chunk = batch_size
        for b, batch in enumerate(batches):
            path = out_dir / f"batch_{b:04d}.csv"
            if path.exists():
                continue
            t0 = time.time()
            too_heavy: list[int] = []
            n_pieces = -(-len(batch) // chunk)
            bounds = np.linspace(0, len(batch), n_pieces + 1).round().astype(int)
            if n_pieces > 1:
                log(f"  {source.name}: batch {b + 1} sent in {n_pieces} pieces of "
                    f"<= {int(np.diff(bounds).max())} rows")
            df = pd.concat([fetch_rows(source, batch.iloc[lo:hi], fetcher=fetcher, min_batch=min_batch,
                                       max_retries=max_retries, wait=wait, too_heavy=too_heavy)
                            for lo, hi in zip(bounds[:-1], bounds[1:])], ignore_index=True)
            if too_heavy:
                chunk = min(chunk, max(min(too_heavy) // 2, 1))
            # dataframe2Collection reads rows with iterrows, which turns `id` into a float
            df["id"] = df["id"].astype("int64")
            got, want = set(df["id"]), set(batch["id"])
            if got != want:
                raise RuntimeError(f"{source.name} batch {b}: {len(want - got)} rows missing, "
                                   f"{len(got - want)} unexpected ids in the Earth Engine response")
            missing_bands = [c for c in source.columns if c not in df.columns]
            if missing_bands:
                raise RuntimeError(f"{source.name} batch {b}: bands missing in the response: {missing_bands}")
            df[["id", *source.columns]].to_csv(path, index=False)
            log(f"{source.name}: batch {b + 1}/{len(batches)} ({len(batch)} rows) saved "
                f"in {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------- assembling
def load_source(raw_dir: Path, source: Source, n_batches: int) -> pd.DataFrame:
    files = [raw_dir / source.name / f"batch_{b:04d}.csv" for b in range(n_batches)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"{source.name}: batches not extracted yet: {missing[:5]}"
                                f"{' ...' if len(missing) > 5 else ''}")
    parts = []
    for f in files:
        part = pd.read_csv(f)
        absent = [c for c in source.columns if c not in part.columns]
        if absent:
            raise RuntimeError(f"{source.name}: {f} lacks {absent} (extracted by an older version); "
                               f"delete {raw_dir / source.name} or use another --run-dir")
        parts.append(part[["id", *source.columns]])   # columns no longer extracted are ignored
    return pd.concat(parts, ignore_index=True)


def assemble(original: pd.DataFrame, rows: pd.DataFrame, raw_dir: Path, sources: list[Source],
             batch_size: int) -> tuple[pd.DataFrame, list[str]]:
    """Merge the extracted sources and put them into a copy of the training table.
    Returns the table and the names of the replaced (extracted) columns."""
    n_batches = -(-len(rows) // batch_size)
    merged = rows[["id"]].copy()
    for source in sources:
        part = load_source(raw_dir, source, n_batches)
        merged = merged.merge(part, on="id", how="inner", validate="one_to_one")
    if len(merged) != len(rows):
        raise RuntimeError(f"{len(rows) - len(merged)} rows lost when merging the sources")

    bands = [c for c in merged.columns if c != "id"]
    merged[bands] = merged[bands].astype(float).replace(FILL_VALUE, np.nan)

    # Sentinel-2 indices, computed as in the API (lower-case band names)
    if all(b in merged.columns for b in S2_BANDS):
        s2 = merged[list(S2_BANDS)].rename(columns=str.lower)
        idx = calculate_indices(s2).drop(columns=list(s2.columns))
        merged = pd.concat([merged, idx], axis=1)

    # Put the new values into the training table, under its column names
    by_lower = {c.lower(): c for c in original.columns}
    unknown = [c for c in merged.columns if c != "id" and c.lower() not in by_lower]
    if unknown:
        raise RuntimeError(f"extracted columns not in the training table: {unknown}")
    new = merged.rename(columns=lambda c: by_lower.get(c.lower(), c)).set_index("id")
    out = original[original["id"].isin(rows["id"])].copy()
    extracted = list(new.columns)
    values = new.loc[out["id"], extracted]
    for c in extracted:
        out[c] = values[c].to_numpy()
    return out, extracted


def compare(old: pd.DataFrame, new: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Per column: how much the new extraction differs from the training table."""
    old = old.set_index("id").loc[new["id"]]
    new = new.set_index("id")
    rows = []
    for c in columns:
        a, b = old[c].astype(float), new[c].astype(float)
        both = a.notna() & b.notna()
        diff = (b - a)[both]
        rows.append({
            "column": c, "n": int(both.sum()),
            "nan_old": int(a.isna().sum()), "nan_new": int(b.isna().sum()),
            "identical": float(np.isclose(a[both], b[both], rtol=1e-6, atol=1e-12).mean()) if both.any() else np.nan,
            "pearson_r": float(np.corrcoef(a[both], b[both])[0, 1]) if both.sum() > 2 and a[both].std() > 0
            and b[both].std() > 0 else np.nan,
            "mean_diff": float(diff.mean()) if both.any() else np.nan,
            "median_abs_diff": float(diff.abs().median()) if both.any() else np.nan,
            "median_rel_diff": float((diff.abs() / a[both].abs().clip(lower=1e-9)).median()) if both.any() else np.nan,
            "note": REDEFINED.get(c, ""),
        })
    return pd.DataFrame(rows).sort_values("identical").reset_index(drop=True)


# ----------------------------------------------------------------------------- main
def initialize_ee(key: str | None, project: str | None) -> None:
    import ee
    if key:
        ee.Initialize(ee.ServiceAccountCredentials(None, key_file=key), project=project)
    else:
        ee.Initialize(project=project)   # credentials from `earthengine authenticate`
    log(f"Earth Engine initialized (earthengine-api {ee.__version__})")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    today = dt.date.today().strftime("%Y%m%d")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="training table (not modified)")
    p.add_argument("--output", type=Path, default=ROOT / "data" / f"data_integrated_cropland_ee{today}.csv")
    p.add_argument("--run-dir", type=Path, default=ROOT / "feature_extraction" / "output" / f"run_{today}",
                   help="saved batches, manifest and comparison (reused to resume)")
    p.add_argument("--key", default=os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"),
                   help="service-account key file (default: $GOOGLE_APPLICATION_CREDENTIALS)")
    p.add_argument("--project", default=None, help="Google Cloud project for Earth Engine (optional)")
    p.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    p.add_argument("--batch-size", type=int, default=MAX_BATCH, help=f"rows per request (max {MAX_BATCH})")
    p.add_argument("--min-batch", type=int, default=250, help="smallest batch when splitting heavy requests")
    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("--wait", type=float, default=30.0, help="first wait before a retry (s), doubled each time")
    p.add_argument("--limit", type=int, default=None, help="only the first N rows (by id), for a test run")
    p.add_argument("--assemble-only", action="store_true", help="do not call Earth Engine; build from saved batches")
    args = p.parse_args(argv)
    if not 1 <= args.batch_size <= MAX_BATCH:
        p.error(f"--batch-size must be between 1 and {MAX_BATCH}")
    if args.output.resolve() == args.input.resolve():
        p.error("--output must differ from --input: the training table is never overwritten")
    return args


def main(argv=None, fetcher=fetch) -> pd.DataFrame:
    args = parse_args(argv)
    sources = [SOURCES[s] for s in args.sources]
    original = pd.read_csv(args.input)
    rows = original[KEYS].sort_values("id").reset_index(drop=True)
    if not rows["id"].is_unique:
        raise ValueError("`id` must be unique in the input table")
    if args.limit:
        rows = rows.head(args.limit)

    run_dir, raw_dir = args.run_dir, args.run_dir / "raw"
    run_dir.mkdir(parents=True, exist_ok=True)
    # The batches on disk are only valid for the same input rows and batch size
    manifest_path = run_dir / "manifest.json"
    setup = {"input": str(args.input), "n_rows": len(rows), "batch_size": args.batch_size, "limit": args.limit}
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    changed = {k: (manifest[k], v) for k, v in setup.items() if k in manifest and manifest[k] != v}
    if changed:
        raise SystemExit(f"{run_dir} was started with other settings {changed}; "
                         f"use the same settings or another --run-dir")
    manifest = {**setup, "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                **manifest,
                "sources": {s.name: {"collection": s.collection, "bands": list(s.bands), "scale_m": s.scale,
                                     "kind": s.kind, "summed_bands": dict(s.sum_bands)} for s in sources}}
    manifest_path.write_text(json.dumps(manifest, indent=2))

    log(f"{len(rows)} rows, {-(-len(rows) // args.batch_size)} batches of <= {args.batch_size}, "
        f"sources: {', '.join(args.sources)}; run dir: {run_dir}")
    if not args.assemble_only:
        if fetcher is fetch:
            initialize_ee(args.key, args.project)
        fetch_all(rows, sources, raw_dir, batch_size=args.batch_size, fetcher=fetcher,
                  min_batch=args.min_batch, max_retries=args.max_retries, wait=args.wait)

    out, extracted = assemble(original, rows, raw_dir, sources, args.batch_size)
    report = compare(original, out, extracted)
    report.to_csv(run_dir / "comparison.csv", index=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    manifest |= {"finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                 "output": str(args.output), "n_output_rows": len(out),
                 "extracted_columns": extracted,
                 "missing_values": {c: int(out[c].isna().sum()) for c in extracted}}
    manifest_path.write_text(json.dumps(manifest, indent=2))

    log(f"wrote {args.output} ({len(out)} rows x {out.shape[1]} columns); "
        f"comparison with the training table: {run_dir / 'comparison.csv'}")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(report.head(15).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
