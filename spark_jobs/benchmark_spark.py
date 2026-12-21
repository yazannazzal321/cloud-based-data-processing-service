import json
import sys
import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum, avg, count, desc
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans


def find_column(columns, candidates):
    lookup = {name.strip().lower(): name for name in columns}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    return None


def main():
    if len(sys.argv) < 4:
        raise ValueError("Usage: benchmark_spark.py <dataset_path> <output_json> <runs>")

    dataset_path = sys.argv[1]
    output_json = sys.argv[2]
    runs = max(1, int(sys.argv[3]))

    spark = (
        SparkSession.builder
        .appName("CloudAnalyticsPerformanceBenchmark")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        df = spark.read.parquet(dataset_path).cache()
        row_count = df.count()  # Read/cache warm-up; excluded from task timings.
        columns = df.columns

        numeric_columns = [
            field.name for field in df.schema.fields
            if field.dataType.typeName() in ("integer", "long", "float", "double", "decimal", "short")
        ]

        category_column = find_column(columns, ["country", "category", "description"])
        numeric_column = find_column(columns, ["quantity", "price", "unitprice", "totalamount"])

        if numeric_column is None and numeric_columns:
            numeric_column = numeric_columns[0]
        if category_column is None:
            category_column = next((name for name in columns if name not in numeric_columns), None)

        if not numeric_column or not category_column:
            raise ValueError("This dataset needs at least one numeric column and one categorical column for grouped aggregation.")

        kmeans_columns = []
        for candidate in ["quantity", "price", "unitprice"]:
            found = find_column(columns, [candidate])
            if found and found in numeric_columns and found not in kmeans_columns:
                kmeans_columns.append(found)
        if len(kmeans_columns) < 2:
            for name in numeric_columns:
                if name not in kmeans_columns and name.strip().lower() not in ("customer id", "customerid", "id", "invoice"):
                    kmeans_columns.append(name)
                if len(kmeans_columns) == 2:
                    break
        if len(kmeans_columns) < 2:
            raise ValueError("K-Means benchmarking requires at least two numeric feature columns.")

        results = {
            "master": spark.sparkContext.master,
            "dataset_path": dataset_path,
            "records_cached": int(row_count),
            "runs": runs,
            "tasks": {
                "grouped_aggregation": {
                    "label": "Grouped Aggregation",
                    "columns": [category_column, numeric_column],
                    "times_seconds": []
                },
                "kmeans": {
                    "label": "K-Means Clustering",
                    "features": kmeans_columns,
                    "clusters": 3,
                    "times_seconds": []
                }
            }
        }

        for run_number in range(1, runs + 1):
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
            results["tasks"]["grouped_aggregation"]["times_seconds"].append(
                round(time.perf_counter() - start, 4)
            )

            features_df = df.select(*[
                col(name).cast("double").alias(name) for name in kmeans_columns
            ])
            for name in kmeans_columns:
                features_df = features_df.filter(col(name).isNotNull())
            features_df = features_df.filter(
                (col(kmeans_columns[0]) > 0) & (col(kmeans_columns[1]) > 0)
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

            start = time.perf_counter()
            model = pipeline.fit(features_df)
            predictions = model.transform(features_df)
            predictions.groupBy("prediction").count().collect()
            results["tasks"]["kmeans"]["times_seconds"].append(
                round(time.perf_counter() - start, 4)
            )

            print("Completed benchmark run", run_number, "of", runs, flush=True)

        with open(output_json, "w", encoding="utf-8") as output_file:
            json.dump(results, output_file, indent=2)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
