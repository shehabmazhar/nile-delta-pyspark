# Databricks notebook source
"""Standalone PySpark Data Preprocessing, Partitioning & Parquet Export Script.

Stage 1 of the ET0 Monthly Forecasting Pipeline:
  1. Extracts any Egypt_*.csv files from zip archives in the UC Volume raw/ directory.
  2. Reads raw TerraClimate CSVs in parallel with an explicit StructType schema.
  3. Filters to Egypt's Nile Delta bounding box [29.75, 30.0, 32.5, 31.75].
  4. Performs quality checks (missing values, invalid temperatures tmmx < tmmn, duplicates)
     with before/after row counts.
  5. Applies Google Earth Engine scaling factors (tmmx*0.1, tmmn*0.1, vpd*0.01).
  6. Repartitions by spatial/temporal keys, broadcast-joins FAO-56 monthly extraterrestrial
     radiation (Ra), and computes Hargreaves-Samani ET0 (mm/day).
  7. Builds exact calendar-aligned lag features (et0_lag1, et0_mean3, et0_lag11, target_et0)
     and cyclical month encodings (sin_month, cos_month) using Window.rangeBetween().
  8. Writes the preprocessed dataset as a year-partitioned Parquet dataset
     (/Volumes/workspace/default/et0_project/parquet/et0_features/) AND as a Unity Catalog
     partitioned Delta table (workspace.default.et0_features).
"""

from __future__ import annotations

import calendar
import json
import math
from pathlib import Path
import time
import zipfile

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

VOLUME_ROOT = Path("/Volumes/workspace/default/et0_project")
RAW_DIR = VOLUME_ROOT / "raw"
DATA_DIR = VOLUME_ROOT / "data"
PARQUET_DIR = VOLUME_ROOT / "parquet" / "et0_features"
OUTPUT_DIR = VOLUME_ROOT / "results_pyspark"

# Nile Delta geographic bounding box: [min_lon, min_lat, max_lon, max_lat]
LON_MIN, LAT_MIN, LON_MAX, LAT_MAX = 29.75, 30.0, 32.5, 31.75

FEATURES = [
    "longitude",
    "latitude",
    "tmmx",
    "tmmn",
    "pr",
    "vpd",
    "et0_mm",
    "et0_lag1",
    "et0_mean3",
    "et0_lag11",
    "sin_month",
    "cos_month",
]

FEATURE_TABLE = "workspace.default.et0_features"


def extract_zips_if_needed(raw_dir: Path, data_dir: Path) -> list[str]:
    """Extract Egypt_*.csv files from zip archives in raw_dir into data_dir if missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    extracted = []
    if not raw_dir.exists():
        return extracted

    for zip_path in sorted(raw_dir.glob("*.zip")):
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".csv"):
                    continue
                target_name = Path(info.filename).name
                if not target_name.startswith("Egypt_"):
                    continue
                dest_path = data_dir / target_name
                if dest_path.exists() and dest_path.stat().st_size == info.file_size:
                    continue
                with zf.open(info, "r") as src, open(dest_path, "wb") as dst:
                    while True:
                        chunk = src.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)
                extracted.append(target_name)
    return extracted


def mean_monthly_ra(year: int, month: int, lat_deg: float) -> float:
    """Compute FAO-56 mean daily extraterrestrial radiation (MJ m^-2 day^-1) for a month."""
    phi = math.radians(lat_deg)
    tan_phi = math.tan(phi)
    sin_phi = math.sin(phi)
    cos_phi = math.cos(phi)

    n_days = calendar.monthrange(year, month)[1]
    start_doy = (calendar.datetime.date(year, month, 1) - calendar.datetime.date(year, 1, 1)).days + 1
    ra_sum = 0.0
    gsc = 0.0820
    for offset in range(n_days):
        doy = start_doy + offset
        angle = 2.0 * math.pi * doy / 365.0
        dr = 1.0 + 0.033 * math.cos(angle)
        delta = 0.409 * math.sin(angle - 1.39)
        arg = max(-1.0, min(1.0, -tan_phi * math.tan(delta)))
        ws = math.acos(arg)
        ra = (
            (24.0 * 60.0 / math.pi)
            * gsc
            * dr
            * (ws * sin_phi * math.sin(delta) + cos_phi * math.cos(delta) * math.sin(ws))
        )
        ra_sum += ra
    return ra_sum / n_days


def main() -> None:
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PARQUET_DIR.parent.mkdir(parents=True, exist_ok=True)

    extracted = extract_zips_if_needed(RAW_DIR, DATA_DIR)
    print(f"Newly extracted CSV files: {len(extracted)}")

    spark = SparkSession.builder.appName("ET0_PySpark_Preprocessing_Parquet").getOrCreate()

    raw_schema = StructType(
        [
            StructField("date", StringType(), True),
            StructField("longitude", DoubleType(), True),
            StructField("latitude", DoubleType(), True),
            StructField("tmmx", DoubleType(), True),
            StructField("tmmn", DoubleType(), True),
            StructField("pr", DoubleType(), True),
            StructField("aet", DoubleType(), True),
            StructField("pet", DoubleType(), True),
            StructField("soil", DoubleType(), True),
            StructField("def", DoubleType(), True),
            StructField("vpd", DoubleType(), True),
        ]
    )

    csv_glob = str(DATA_DIR / "Egypt_*.csv")
    raw_df = (
        spark.read.option("header", "true")
        .schema(raw_schema)
        .csv(csv_glob)
        .select("date", "longitude", "latitude", "tmmx", "tmmn", "pr", "vpd")
    )
    source_rows = raw_df.count()

    # Step 1: Spatial filter to Nile Delta bounding box
    bbox_df = raw_df.filter(
        (F.col("longitude") >= LON_MIN)
        & (F.col("longitude") <= LON_MAX)
        & (F.col("latitude") >= LAT_MIN)
        & (F.col("latitude") <= LAT_MAX)
    )
    bbox_rows = bbox_df.count()

    # Step 2: Missing values & invalid temperature check
    no_nulls_df = bbox_df.dropna(subset=["date", "longitude", "latitude", "tmmx", "tmmn", "pr", "vpd"])
    missing_dropped = bbox_rows - no_nulls_df.count()

    valid_temp_df = no_nulls_df.filter(F.col("tmmx") >= F.col("tmmn"))
    invalid_temp_dropped = (bbox_rows - missing_dropped) - valid_temp_df.count()

    # Step 3: Calendar parsing, coordinate rounding, deduplication, and unit scaling
    parsed_df = (
        valid_temp_df.withColumn("year", F.substring("date", 1, 4).cast("int"))
        .withColumn("month", F.substring("date", 6, 2).cast("int"))
        .withColumn("month_id", F.col("year") * 12 + F.col("month"))
        .withColumn("longitude", F.round("longitude", 6))
        .withColumn("latitude", F.round("latitude", 6))
    )
    before_dedup = parsed_df.count()
    dedup_df = parsed_df.dropDuplicates(["longitude", "latitude", "month_id"])
    clean_rows = dedup_df.count()
    duplicates_dropped = before_dedup - clean_rows

    # Repartition by coordinate keys before Window lag computation so each site's timeline
    # stays co-located on a single partition without repeated shuffles.
    clean_df = (
        dedup_df.withColumn("tmmx", F.col("tmmx") * 0.1)
        .withColumn("tmmn", F.col("tmmn") * 0.1)
        .withColumn("vpd", F.col("vpd") * 0.01)
        .repartition("longitude", "latitude")
    )

    # Step 4: Broadcast FAO-56 monthly extraterrestrial radiation (Ra) & compute ET0
    ym_lat_rows = clean_df.select("year", "month", "latitude").distinct().collect()
    ra_rows = [
        (
            int(r["year"]),
            int(r["month"]),
            float(r["latitude"]),
            mean_monthly_ra(int(r["year"]), int(r["month"]), float(r["latitude"])),
        )
        for r in ym_lat_rows
    ]
    ra_df = spark.createDataFrame(ra_rows, schema=["year", "month", "latitude", "ra"])

    with_et0 = clean_df.join(F.broadcast(ra_df), on=["year", "month", "latitude"], how="left").withColumn(
        "et0_mm",
        F.lit(0.0023 * 0.408)
        * F.col("ra")
        * (((F.col("tmmx") + F.col("tmmn")) * 0.5) + F.lit(17.8))
        * F.sqrt(F.greatest(F.col("tmmx") - F.col("tmmn"), F.lit(0.0))),
    )

    # Step 5: Exact month_id-aligned lag features & target via Spark Window rangeBetween
    site_w = Window.partitionBy("longitude", "latitude").orderBy("month_id")

    feat_df = (
        with_et0.withColumn("et0_lag1", F.first("et0_mm").over(site_w.rangeBetween(-1, -1)))
        .withColumn("et0_lag2", F.first("et0_mm").over(site_w.rangeBetween(-2, -2)))
        .withColumn("et0_lag11", F.first("et0_mm").over(site_w.rangeBetween(-11, -11)))
        .withColumn("target_et0", F.first("et0_mm").over(site_w.rangeBetween(1, 1)))
        .withColumn("et0_mean3", (F.col("et0_mm") + F.col("et0_lag1") + F.col("et0_lag2")) / F.lit(3.0))
        .withColumn("target_month", (F.col("month_id") % 12) + 1)
        .withColumn("target_year", F.floor(F.col("month_id") / 12))
        .withColumn("sin_month", F.sin(F.lit(2.0 * math.pi) * F.col("target_month") / F.lit(12.0)))
        .withColumn("cos_month", F.cos(F.lit(2.0 * math.pi) * F.col("target_month") / F.lit(12.0)))
        .withColumn("date_str", F.format_string("%04d-%02d-01", F.col("year"), F.col("month")))
        .withColumn("target_date", F.format_string("%04d-%02d-01", F.col("target_year"), F.col("target_month")))
        .dropna(subset=FEATURES + ["target_et0"])
    )

    # Step 6: Repartition by year and write partitioned Parquet files + partitioned Delta table
    partitioned_df = feat_df.repartition("year")

    (
        partitioned_df.write.mode("overwrite")
        .partitionBy("year")
        .option("compression", "snappy")
        .parquet(str(PARQUET_DIR))
    )

    (
        partitioned_df.write.mode("overwrite")
        .partitionBy("year")
        .option("overwriteSchema", "true")
        .saveAsTable(FEATURE_TABLE)
    )

    # Verify partitioned Parquet readback & partition pruning
    parquet_check = spark.read.parquet(str(PARQUET_DIR))
    stats_row = parquet_check.agg(
        F.count("*").alias("feature_rows_total"),
        F.min("date_str").alias("min_date"),
        F.max("date_str").alias("max_date"),
        F.countDistinct("year").alias("partition_count"),
    ).collect()[0]

    partition_dirs = sorted(p.name for p in PARQUET_DIR.glob("year=*"))
    parquet_bytes = sum(p.stat().st_size for p in PARQUET_DIR.rglob("*.parquet"))

    summary = {
        "stage": "PySpark Preprocessing, Partitioning & Parquet Export",
        "parquet_path": str(PARQUET_DIR),
        "parquet_compression": "snappy",
        "partition_column": "year",
        "partition_count": int(stats_row["partition_count"]),
        "sample_partitions": partition_dirs[:5] + ["..."] + partition_dirs[-3:] if len(partition_dirs) > 8 else partition_dirs,
        "parquet_total_bytes": parquet_bytes,
        "feature_table": FEATURE_TABLE,
        "source_rows_scanned": source_rows,
        "nile_delta_bbox_rows": bbox_rows,
        "missing_rows_dropped": missing_dropped,
        "invalid_temperature_rows_dropped": invalid_temp_dropped,
        "duplicate_rows_dropped": duplicates_dropped,
        "clean_nile_delta_rows": clean_rows,
        "feature_rows_total": int(stats_row["feature_rows_total"]),
        "min_feature_date": stats_row["min_date"],
        "max_feature_date": stats_row["max_date"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUTPUT_DIR / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
