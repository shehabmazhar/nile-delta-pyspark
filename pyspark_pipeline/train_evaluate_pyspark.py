# Databricks notebook source
"""Standalone Spark MLlib Training & Evaluation Script.

Stage 2 of the ET0 Monthly Forecasting Pipeline:
  1. Reads the preprocessed Unity Catalog Delta table: workspace.default.et0_features.
  2. Splits records chronologically into Train (< 2005-03), Validation (2005-03 to 2015-01),
     and Test (>= 2015-02).
  3. Tunes and trains Spark MLlib Pipeline (VectorAssembler + GBTRegressor).
  4. Evaluates against three domain baselines (Persistence, Three-month mean, Same month last year).
  5. Writes evaluation metrics and test forecasts to Unity Catalog Delta tables:
       workspace.default.et0_metrics
       workspace.default.et0_predictions
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

OUTPUT_DIR = Path("/Volumes/workspace/default/et0_project/results_pyspark")
FEATURE_TABLE = "workspace.default.et0_features"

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

    spark = SparkSession.builder.appName("ET0_PySpark_Training_Eval").getOrCreate()
    uc_features = spark.table(FEATURE_TABLE)

    train_df = uc_features.filter(F.col("month_id") < VALIDATION_START_ID)
    val_df = uc_features.filter(
        (F.col("month_id") >= VALIDATION_START_ID) & (F.col("month_id") < TEST_START_ID)
    )
    test_df = uc_features.filter(F.col("month_id") >= TEST_START_ID)

    train_count = train_df.count()
    val_count = val_df.count()
    test_count = test_df.count()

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
        val_mae = float(mae_eval.evaluate(fitted.transform(val_df)))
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

    metrics_spark_df.toPandas().to_csv(OUTPUT_DIR / "metrics_pyspark.csv", index=False)

    summary = {
        "stage": "Spark MLlib GBTRegressor Training & Baseline Evaluation",
        "train_rows": train_count,
        "validation_rows": val_count,
        "test_rows": test_count,
        "candidates": candidates,
        "selected": {"maxDepth": best_depth, "maxIter": 50, "validation_MAE": best_val_mae},
        "test_metrics": metrics_rows,
        "uc_tables": ["workspace.default.et0_metrics", "workspace.default.et0_predictions"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUTPUT_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
