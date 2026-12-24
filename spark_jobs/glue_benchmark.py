import json
import sys
import time
import statistics
from datetime import datetime, timezone
from urllib.parse import urlparse

import boto3

from awsglue.utils import getResolvedOptions
from awsglue.context import GlueContext
from awsglue.job import Job

from pyspark.context import SparkContext
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    sum as spark_sum,
    avg,
    count,
    desc
)
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans


def find_column(columns, candidates):
    lookup = {name.strip().lower(): name for name in columns}

    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]

    return None


def calculate_summary(times):
    return {
        "runs": len(times),
        "times_seconds": times,
        "average_seconds": round(statistics.mean(times), 4),
        "median_seconds": round(statistics.median(times), 4),
        "minimum_seconds": round(min(times), 4),
        "maximum_seconds": round(max(times), 4)
    }


def save_json_to_s3(output_path, results):
    parsed = urlparse(output_path)

    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("OUTPUT_PATH must be an s3:// URI")

    key = parsed.path.lstrip("/")

    if not key:
        raise ValueError("OUTPUT_PATH must include an S3 object key")

    s3 = boto3.client("s3", region_name="eu-north-1")

    s3.put_object(
        Bucket=parsed.netloc,
        Key=key,
        Body=json.dumps(results, indent=2).encode("utf-8"),
        ContentType="application/json"
    )


def main():
    args = getResolvedOptions(
        sys.argv,
        [
            "JOB_NAME",
            "DATASET_PATH",
            "OUTPUT_PATH",
            "RUNS",
            "REQUESTED_WORKERS"
        ]
    )

    dataset_path = args["DATASET_PATH"]
    output_path = args["OUTPUT_PATH"]
    runs = max(1, int(args["RUNS"]))
    requested_workers = int(args["REQUESTED_WORKERS"])

    if requested_workers < 2:
        raise ValueError(
            "AWS Glue Spark requires at least 2 workers "
            "for this benchmark configuration."
        )

    sc = SparkContext.getOrCreate()
    glue_context = GlueContext(sc)
    spark = glue_context.spark_session

    job = Job(glue_context)
    job.init(args["JOB_NAME"], args)

    spark.sparkContext.setLogLevel("ERROR")

    df = None

    try:
        print("Reading dataset:", dataset_path, flush=True)

        df = spark.read.parquet(dataset_path).cache()

        # Warm-up and cache loading are excluded from task timings.
        row_count = df.count()
        columns = df.columns

        numeric_columns = [
            field.name
            for field in df.schema.fields
            if field.dataType.typeName() in (
                "integer", "long", "float", "double",
                "decimal", "short"
            )
        ]

        category_column = find_column(
            columns, ["country", "category", "description"]
        )

        numeric_column = find_column(
            columns, ["quantity", "price", "unitprice", "totalamount"]
        )

        if numeric_column is None and numeric_columns:
            numeric_column = numeric_columns[0]

        if category_column is None:
            category_column = next(
                (name for name in columns if name not in numeric_columns),
                None
            )

        if not numeric_column or not category_column:
            raise ValueError(
                "Dataset needs a numeric and a categorical column."
            )

        kmeans_columns = []

        for candidate in ["quantity", "price", "unitprice"]:
            found = find_column(columns, [candidate])

            if (
                found
                and found in numeric_columns
                and found not in kmeans_columns
            ):
                kmeans_columns.append(found)

        if len(kmeans_columns) < 2:
            for name in numeric_columns:
                if name not in kmeans_columns and name.strip().lower() not in (
                    "customer id", "customerid", "id", "invoice"
                ):
                    kmeans_columns.append(name)

                if len(kmeans_columns) == 2:
                    break

        if len(kmeans_columns) < 2:
            raise ValueError(
                "K-Means requires at least two numeric feature columns."
            )

        results = {
            "job_name": args["JOB_NAME"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "spark_version": spark.version,
            "spark_master": spark.sparkContext.master,
            "dataset_path": dataset_path,
            "records_cached": int(row_count),
            "columns": columns,
            "glue_requested_workers": requested_workers,
            "glue_driver_workers": 1,
            "executor_workers_configured": requested_workers - 1,
            "runs": runs,
            "warmup_count_excluded": True,
            "tasks": {
                "grouped_aggregation": {
                    "label": "Grouped Aggregation",
                    "columns": [category_column, numeric_column],
                    "measurements": []
                },
                "kmeans": {
                    "label": "K-Means Clustering",
                    "features": kmeans_columns,
                    "clusters": 3,
                    "seed": 42,
                    "max_iter": 20,
                    "measurements": []
                }
            }
        }

        features_df = df.select(*[
            col(name).cast("double").alias(name)
            for name in kmeans_columns
        ])

        for name in kmeans_columns:
            features_df = features_df.filter(col(name).isNotNull())

        features_df = features_df.filter(
            (col(kmeans_columns[0]) > 0)
            & (col(kmeans_columns[1]) > 0)
        )

        assembler = VectorAssembler(
            inputCols=kmeans_columns,
            outputCol="raw_features",
            handleInvalid="skip"
        )

        scaler = StandardScaler(
            inputCol="raw_features",
            outputCol="features",
            withMean=True,
            withStd=True
        )

        kmeans = KMeans(
            featuresCol="features",
            predictionCol="prediction",
            k=3,
            seed=42,
            maxIter=20
        )

        pipeline = Pipeline(stages=[assembler, scaler, kmeans])

        for run_number in range(1, runs + 1):

            # Task 1: Grouped Aggregation
            start = time.perf_counter()

            (
                df.groupBy(col(category_column))
                .agg(
                    count("*").alias("records"),
                    spark_sum(col(numeric_column)).alias("total"),
                    avg(col(numeric_column)).alias("average")
                )
                .orderBy(desc("total"))
                .limit(20)
                .collect()
            )

            aggregation_time = round(
                time.perf_counter() - start, 4
            )

            results["tasks"]["grouped_aggregation"][
                "measurements"
            ].append(aggregation_time)

            # Task 2: K-Means
            start = time.perf_counter()

            model = pipeline.fit(features_df)
            predictions = model.transform(features_df)

            predictions.groupBy("prediction").count().collect()

            kmeans_time = round(
                time.perf_counter() - start, 4
            )

            results["tasks"]["kmeans"]["measurements"].append(
                kmeans_time
            )

            print(
                f"Completed run {run_number}/{runs} | "
                f"Aggregation: {aggregation_time}s | "
                f"K-Means: {kmeans_time}s",
                flush=True
            )

        for task in results["tasks"].values():
            task["summary"] = calculate_summary(
                task["measurements"]
            )

        save_json_to_s3(output_path, results)

        print("Benchmark results saved to:", output_path, flush=True)
        print(json.dumps(results, indent=2), flush=True)

        job.commit()

    finally:
        if df is not None:
            df.unpersist()
        spark.stop()


if __name__ == "__main__":
    main()
