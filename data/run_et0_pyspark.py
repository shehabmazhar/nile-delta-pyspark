# Databricks notebook source
"""End-to-End PySpark + Spark MLlib ET0 Monthly Forecasting Pipeline.

100% Spark DataFrame ETL + Window feature engineering + Spark MLlib GBTRegressor:
  - Reads raw TerraClimate CSVs in parallel via spark.read.csv(...)
  - Filters Nile Delta bounding box [29.75, 30.0, 32.5, 31.75] & validates data quality
  - Applies Earth Engine scaling & broadcast-joins FAO-56 monthly Ra for Hargreaves-Samani ET0
  - Builds exact month_id-aligned lag features (et0_lag1, et0_mean3, et0_lag11, target_et0)
    using PySpark Window rangeBetween()
  - Saves feature table to Unity Catalog: workspace.default.et0_features
  - Trains & tunes PySpark MLlib GBTRegressor (maxBins/maxDepth) on train/val/test splits
  - Evaluates GBTRegressor and 3 baselines in Spark SQL
  - Saves Unity Catalog Delta tables:
      workspace.default.et0_features
      workspace.default.et0_metrics
      workspace.default.et0_predictions
  - Writes summary & CSV exports to /Volumes/workspace/default/et0_project/results_pyspark/
"""

from __future__ import annotations

import calendar
import json
import math
from pathlib import Path
import time
import zipfile

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

VOLUME_ROOT = Path("/Volumes/workspace/default/et0_project")
RAW_DIR = VOLUME_ROOT / "raw"
DATA_DIR = VOLUME_ROOT / "data"
OUTPUT_DIR = VOLUME_ROOT / "results_pyspark"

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

VALIDATION_START_ID = 2005 * 12 + 3
TEST_START_ID = 2015 * 12 + 2


def extract_zips_if_needed(raw_dir: Path, data_dir: Path) -> list[str]:
    """Ensure any Egypt_*.csv files inside raw zip archives are extracted to data_dir."""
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


def compute_spark_metrics(df, target_col: str, pred_col: str, model_name: str) -> dict:
    """Compute MAE, MSE, RMSE in PySpark without collecting predictions to the driver."""
    agg_row = (
        df.select(
            F.avg(F.abs(F.col(target_col) - F.col(pred_col))).alias("MAE"),
            F.avg(F.pow(F.col(target_col) - F.col(pred_col), 2)).alias("MSE"),
        )
        .collect()[0]
    )
    mae = float(agg_row["MAE"])
    mse = float(agg_row["MSE"])
    return {"model": model_name, "MAE": mae, "MSE": mse, "RMSE": math.sqrt(mse)}


def main() -> None:
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    extracted = extract_zips_if_needed(RAW_DIR, DATA_DIR)
    print(f"Newly extracted CSV files: {len(extracted)}")

    spark = SparkSession.builder.appName("ET0_Monthly_PySpark_Pipeline").getOrCreate()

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

    # Filter to Nile Delta bounding box, drop nulls & invalid temperatures, deduplicate
    clean_df = (
        raw_df.filter(
            (F.col("longitude") >= LON_MIN)
            & (F.col("longitude") <= LON_MAX)
            & (F.col("latitude") >= LAT_MIN)
            & (F.col("latitude") <= LAT_MAX)
        )
        .dropna(subset=["date", "longitude", "latitude", "tmmx", "tmmn", "pr", "vpd"])
        .filter(F.col("tmmx") >= F.col("tmmn"))
        .withColumn("year", F.substring("date", 1, 4).cast("int"))
        .withColumn("month", F.substring("date", 6, 2).cast("int"))
        .withColumn("month_id", F.col("year") * 12 + F.col("month"))
        .withColumn("longitude", F.round("longitude", 6))
        .withColumn("latitude", F.round("latitude", 6))
        .dropDuplicates(["longitude", "latitude", "month_id"])
        .withColumn("tmmx", F.col("tmmx") * 0.1)
        .withColumn("tmmn", F.col("tmmn") * 0.1)
        .withColumn("vpd", F.col("vpd") * 0.01)
    )

    # Broadcast lookup table for FAO-56 monthly extraterrestrial radiation Ra
    ym_lat_rows = clean_df.select("year", "month", "latitude").distinct().collect()
    ra_rows = [
        (int(r["year"]), int(r["month"]), float(r["latitude"]), mean_monthly_ra(int(r["year"]), int(r["month"]), float(r["latitude"])))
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

    # Exact month_id-aligned lags & next-month target using Spark Window rangeBetween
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

    # Persist engineered features as a Unity Catalog Delta table (replaces driver-side caching)
    feat_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("workspace.default.et0_features")
    uc_features = spark.table("workspace.default.et0_features")

    stats_row = uc_features.agg(
        F.count("*").alias("feature_rows_total"),
        F.min("date_str").alias("min_date"),
        F.max("date_str").alias("max_date"),
    ).collect()[0]

    train_df = uc_features.filter(F.col("month_id") < VALIDATION_START_ID)
    val_df = uc_features.filter(
        (F.col("month_id") >= VALIDATION_START_ID) & (F.col("month_id") < TEST_START_ID)
    )
    test_df = uc_features.filter(F.col("month_id") >= TEST_START_ID)

    train_count = train_df.count()
    val_count = val_df.count()
    test_count = test_df.count()

    # Distributed Spark MLlib Pipeline: VectorAssembler + GBTRegressor
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
    mae_eval = RegressionEvaluator(labelCol="target_et0", predictionCol="prediction", metricName="mae")

    candidates = []
    best_model = None
    best_depth = None
    best_val_mae = float("inf")

    for max_depth in (3, 5):
        gbt = GBTRegressor(
            featuresCol="features",
            labelCol="target_et0",
            predictionCol="prediction",
            maxDepth=max_depth,
            maxIter=50,
            stepSize=0.1,
            seed=42,
        )
        pipeline = Pipeline(stages=[assembler, gbt])
        fitted = pipeline.fit(train_df)
        val_preds = fitted.transform(val_df)
        val_mae = float(mae_eval.evaluate(val_preds))
        candidates.append({"maxDepth": max_depth, "maxIter": 50, "validation_MAE": val_mae})
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_model = fitted
            best_depth = max_depth

    test_scored = best_model.transform(test_df).withColumnRenamed("prediction", "gbt_prediction")

    metrics_rows = [
        compute_spark_metrics(test_scored, "target_et0", "et0_mm", "Persistence"),
        compute_spark_metrics(test_scored, "target_et0", "et0_mean3", "Three-month mean"),
        compute_spark_metrics(test_scored, "target_et0", "et0_lag11", "Same month last year"),
        compute_spark_metrics(test_scored, "target_et0", "gbt_prediction", "PySpark MLlib GBTRegressor"),
    ]

    metrics_spark_df = spark.createDataFrame(metrics_rows)
    metrics_spark_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("workspace.default.et0_metrics")

    pred_uc = test_scored.select(
        "longitude",
        "latitude",
        F.col("date_str").alias("date"),
        "target_date",
        "target_et0",
        F.col("et0_mm").alias("persistence"),
        F.col("et0_mean3").alias("three_month_mean"),
        F.col("et0_lag11").alias("same_month_last_year"),
        F.col("gbt_prediction").alias("pyspark_gbt"),
    )
    pred_uc.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("workspace.default.et0_predictions")

    # Export metrics CSV and summary JSON to the UC Volume
    metrics_spark_df.toPandas().to_csv(OUTPUT_DIR / "metrics_pyspark.csv", index=False)

    summary = {
        "engine": "PySpark DataFrames + Window + Spark MLlib GBTRegressor",
        "source_rows_scanned": source_rows,
        "feature_rows_total": int(stats_row["feature_rows_total"]),
        "min_feature_date": stats_row["min_date"],
        "max_feature_date": stats_row["max_date"],
        "train_rows": train_count,
        "validation_rows": val_count,
        "test_rows": test_count,
        "candidates": candidates,
        "selected": {"maxDepth": best_depth, "maxIter": 50, "validation_MAE": best_val_mae},
        "test_metrics": metrics_rows,
        "uc_tables": [
            "workspace.default.et0_features",
            "workspace.default.et0_metrics",
            "workspace.default.et0_predictions",
        ],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUTPUT_DIR / "summary_pyspark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
