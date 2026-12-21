
import sys
import json
import math
import builtins

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    countDistinct,
    when,
    trim,
    avg,
    stddev,
    min,
    max,
    desc,
    sum as spark_sum,
    upper,
    pmod,
    xxhash64,
    lit
)
from pyspark.sql.types import NumericType
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    VectorAssembler,
    StandardScaler,
    Imputer,
    StringIndexer,
    OneHotEncoder
)
from pyspark.ml.clustering import KMeans
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# =====================================
# DYNAMIC ANALYTICS
# =====================================

def generate_dynamic_analytics(df, run_category=True, run_grouped=True, run_correlations=True):

    # Identify suitable columns
    numeric_columns = [
        field.name
        for field in df.schema.fields
        if isinstance(field.dataType, NumericType)
        and field.name.lower() != "id"
        and not field.name.lower().endswith("_id")
        and not field.name.lower().endswith("_code")
    ]

    categorical_columns = [
        field.name
        for field in df.schema.fields
        if field.dataType.simpleString() == "string"
    ]

    analytics = {
        "category_distributions": [],
        "grouped_aggregations": [],
        "numeric_correlations": [],
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns
    }

    # =====================================
    # ANALYSIS 1: CATEGORY DISTRIBUTION
    # =====================================

    for category in (categorical_columns[:5] if run_category else []):

        results = (
            df.groupBy(col(f"`{category}`"))
            .count()
            .orderBy(desc("count"))
            .limit(10)
            .collect()
        )

        analytics["category_distributions"].append({
            "column": category,
            "values": [
                {
                    "value": (
                        str(row[category])
                        if row[category] is not None
                        else "NULL"
                    ),
                    "count": row["count"]
                }
                for row in results
            ]
        })

    # =====================================
    # ANALYSIS 2: GROUPED AGGREGATIONS
    # =====================================

    for category in (categorical_columns[:5] if run_grouped else []):

        distinct_count = (
            df.select(col(f"`{category}`"))
            .distinct()
            .limit(51)
            .count()
        )

        # Avoid grouping by columns with too many unique values
        if distinct_count > 50:
            continue

        for numeric_column in numeric_columns[:5]:

            grouped = (
                df.groupBy(col(f"`{category}`"))
                .agg(
                    count("*").alias("records"),
                    spark_sum(
                        col(f"`{numeric_column}`")
                    ).alias("total"),
                    avg(
                        col(f"`{numeric_column}`")
                    ).alias("average")
                )
                .orderBy(desc("total"))
                .limit(10)
                .collect()
            )

            analytics["grouped_aggregations"].append({
                "category_column": category,
                "numeric_column": numeric_column,
                "groups": [
                    {
                        "category": (
                            str(row[category])
                            if row[category] is not None
                            else "NULL"
                        ),
                        "records": row["records"],
                        "total": row["total"],
                        "average": row["average"]
                    }
                    for row in grouped
                ]
            })

    # =====================================
    # ANALYSIS 3: NUMERIC CORRELATIONS
    # =====================================

    for i in range(len(numeric_columns)) if run_correlations else []:

        for j in range(i + 1, len(numeric_columns)):

            first_column = numeric_columns[i]
            second_column = numeric_columns[j]

            correlation = df.stat.corr(
                first_column,
                second_column
            )

            if correlation is not None and math.isfinite(correlation):
                correlation = round(float(correlation), 4)
            else:
                correlation = None

            analytics["numeric_correlations"].append({
                "column_1": first_column,
                "column_2": second_column,
                "correlation": correlation
            })

    return analytics


# =====================================
# MACHINE LEARNING ANALYTICS
# =====================================


def generate_ml_analytics(df, run_kmeans=True, run_classification=True):

    results = {
        "kmeans": {
            "status": "skipped",
            "reason": None,
            "clusters": []
        },
        "classification": {
            "status": "skipped",
            "reason": None,
            "target_column": None,
            "accuracy": None,
            "f1_score": None
        }
    }

    # Identify numeric feature columns and exclude identifiers
    numeric_columns = [
        field.name
        for field in df.schema.fields
        if isinstance(field.dataType, NumericType)
        and field.name.lower() != "id"
        and not field.name.lower().endswith("_id")
        and not field.name.lower().endswith("_code")
        and field.name.lower() != "customerid"
    ]

    row_count = df.count()

    
    # =====================================
    # TASK 1: KMEANS CLUSTERING
    # =====================================

    numeric_columns = [
        column
        for column in numeric_columns
        if column.lower() not in {
            "id",
            "customerid",
            "totalamount"
        }
    ]

    if not run_kmeans:
        results["kmeans"]["reason"] = "Not selected by the user."
    elif len(numeric_columns) >= 2 and row_count >= 3:

        try:

            # Keep valid positive values for clustering
            clustering_df = df

            for column in numeric_columns:
                clustering_df = clustering_df.filter(
                    col(column).isNotNull() &
                    (col(column) > 0)
                )

            # Calculate IQR bounds to reduce extreme values
            for column in numeric_columns:

                quantiles = clustering_df.approxQuantile(
                    column,
                    [0.25, 0.75],
                    0.01
                )

                if len(quantiles) == 2:

                    q1, q3 = quantiles
                    iqr = q3 - q1

                    lower_bound = builtins.max(0, q1 - 1.5 * iqr)
                    upper_bound = q3 + 1.5 * iqr

                    clustering_df = clustering_df.filter(
                        (col(column) >= lower_bound) &
                        (col(column) <= upper_bound)
                    )

            if clustering_df.count() < 3:
                raise ValueError(
                    "Not enough valid records for clustering."
                )

            imputed_columns = [
                f"{column}_imputed"
                for column in numeric_columns
            ]

            imputer = Imputer(
                inputCols=numeric_columns,
                outputCols=imputed_columns
            )

            assembler = VectorAssembler(
                inputCols=imputed_columns,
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
                seed=42
            )

            pipeline = Pipeline(
                stages=[imputer, assembler, scaler, kmeans]
            )

            model = pipeline.fit(clustering_df)

            predictions = model.transform(clustering_df)

            cluster_results = (
                predictions
                .groupBy("prediction")
                .count()
                .orderBy("prediction")
                .collect()
            )

            results["kmeans"] = {
                "status": "completed",
                "reason": None,
                "features": numeric_columns,
                "number_of_clusters": 3,
                "records_used": clustering_df.count(),
                "clusters": [
                    {
                        "cluster": int(row["prediction"]),
                        "records": int(row["count"])
                    }
                    for row in cluster_results
                ]
            }

        except Exception as e:

            results["kmeans"]["reason"] = str(e)

    else:

        results["kmeans"]["reason"] = (
            "At least two numeric columns and three records are required."
        )


    # =====================================
    # TASK 2: CLASSIFICATION
    # =====================================

    if not run_classification:
        results["classification"]["reason"] = "Not selected by the user."
        return results

    # Use an existing recognized target when available.
    # For Online Retail datasets, derive IsCancelled from the invoice prefix.
    target_names = {
        "label",
        "target",
        "class",
        "outcome",
        "status",
        "churn",
        "fraud",
        "is_fraud",
        "iscancelled",
        "is_cancelled",
        "approved",
        "survived",
        "diagnosis",
        "species"
    }

    target_candidates = [
        field.name
        for field in df.schema.fields
        if field.name.lower() in target_names
    ]

    classification_source = df
    target_column = target_candidates[0] if target_candidates else None
    derived_target = False

    if target_column is None and "Invoice" in df.columns:

        classification_source = df.withColumn(
            "IsCancelled",
            when(
                upper(trim(col("Invoice").cast("string"))).startswith("C"),
                1
            ).otherwise(0)
        )

        target_column = "IsCancelled"
        derived_target = True

    if target_column is None:

        results["classification"]["reason"] = (
            "No recognized target column was found and no supported target "
            "could be derived from the available columns."
        )

    elif row_count < 20:

        results["classification"]["target_column"] = target_column
        results["classification"]["reason"] = (
            "At least 20 records are required."
        )

    else:

        try:

            # Exclude identifiers, target leakage, and fields that directly
            # encode the cancellation rule. Quantity is excluded because
            # cancelled retail lines commonly contain negative quantities.
            excluded_features = {
                target_column.lower(),
                "id",
                "invoice",
                "invoicedate",
                "invoice_date",
                "customerid",
                "customer id",
                "quantity",
                "totalamount",
                "total_amount",
                "stockcode",
                "description"
            }

            feature_columns = [
                column
                for column in numeric_columns
                if column.lower() not in excluded_features
            ]

            # Country is a useful categorical feature for Online Retail.
            categorical_features = [
                column
                for column in ["Country"]
                if column in classification_source.columns
                and column.lower() not in excluded_features
            ]

            if not feature_columns and not categorical_features:
                raise ValueError(
                    "No suitable numeric or categorical feature columns are available."
                )

            # Convert target values into numeric labels.
            classification_df = classification_source.withColumn(
                "ml_target",
                col(target_column).cast("string")
            )

            label_indexer = StringIndexer(
                inputCol="ml_target",
                outputCol="ml_label",
                handleInvalid="skip"
            )

            indexed_df = label_indexer.fit(classification_df).transform(classification_df)

            class_count = indexed_df.select("ml_label").distinct().count()

            if class_count < 2 or class_count > 10:
                raise ValueError(
                    "Classification requires between 2 and 10 classes."
                )

            # Keep all rows from the same invoice in one split to reduce
            # train/test leakage between lines belonging to one transaction.
            if "Invoice" in indexed_df.columns:
                split_df = indexed_df.withColumn(
                    "_split_bucket",
                    pmod(xxhash64(col("Invoice").cast("string")), lit(5))
                )
                training_data = split_df.filter(col("_split_bucket") != 0).drop("_split_bucket")
                testing_data = split_df.filter(col("_split_bucket") == 0).drop("_split_bucket")
            else:
                training_data, testing_data = indexed_df.randomSplit(
                    [0.8, 0.2],
                    seed=42
                )

            training_count = training_data.count()
            testing_count = testing_data.count()

            if training_count < 10 or testing_count < 2:
                raise ValueError(
                    "Not enough records for a reliable train/test split."
                )

            # Report class balance and a majority-class baseline.
            class_distribution_rows = (
                indexed_df.groupBy("ml_target", "ml_label")
                .count()
                .orderBy("ml_label")
                .collect()
            )

            total_labeled = sum(row["count"] for row in class_distribution_rows)
            majority_count = builtins.max((row["count"] for row in class_distribution_rows), default=0)
            baseline_accuracy = (
                float(majority_count / total_labeled)
                if total_labeled else 0.0
            )

            class_distribution = [
                {
                    "class": str(row["ml_target"]),
                    "records": int(row["count"]),
                    "percentage": round((row["count"] / total_labeled) * 100, 2)
                    if total_labeled else 0
                }
                for row in class_distribution_rows
            ]

            pipeline_stages = []
            assembler_inputs = []

            # Impute numeric features when available.
            if feature_columns:
                imputed_columns = [
                    f"class_feature_{i}"
                    for i in range(len(feature_columns))
                ]

                imputer = Imputer(
                    inputCols=feature_columns,
                    outputCols=imputed_columns
                )

                pipeline_stages.append(imputer)
                assembler_inputs.extend(imputed_columns)

            # One-hot encode categorical features instead of assigning
            # arbitrary numeric order to categories.
            if categorical_features:
                indexed_categories = [
                    f"class_category_{i}"
                    for i in range(len(categorical_features))
                ]
                encoded_categories = [
                    f"class_category_vector_{i}"
                    for i in range(len(categorical_features))
                ]

                for input_column, output_column in zip(
                    categorical_features,
                    indexed_categories
                ):
                    pipeline_stages.append(
                        StringIndexer(
                            inputCol=input_column,
                            outputCol=output_column,
                            handleInvalid="keep"
                        )
                    )

                pipeline_stages.append(
                    OneHotEncoder(
                        inputCols=indexed_categories,
                        outputCols=encoded_categories,
                        handleInvalid="keep"
                    )
                )
                assembler_inputs.extend(encoded_categories)

            assembler = VectorAssembler(
                inputCols=assembler_inputs,
                outputCol="features",
                handleInvalid="skip"
            )

            classifier = LogisticRegression(
                featuresCol="features",
                labelCol="ml_label",
                maxIter=50
            )

            pipeline_stages.extend([assembler, classifier])

            pipeline = Pipeline(stages=pipeline_stages)
            model = pipeline.fit(training_data)
            predictions = model.transform(testing_data)

            accuracy = MulticlassClassificationEvaluator(
                labelCol="ml_label",
                predictionCol="prediction",
                metricName="accuracy"
            ).evaluate(predictions)

            f1_score = MulticlassClassificationEvaluator(
                labelCol="ml_label",
                predictionCol="prediction",
                metricName="f1"
            ).evaluate(predictions)

            results["classification"] = {
                "status": "completed",
                "reason": None,
                "target_column": target_column,
                "target_derived": derived_target,
                "target_rule": "Invoice starts with C" if derived_target else None,
                "features": feature_columns + categorical_features,
                "training_records": training_count,
                "testing_records": testing_count,
                "classes": int(class_count),
                "class_distribution": class_distribution,
                "baseline_accuracy": round(baseline_accuracy, 4),
                "accuracy": round(float(accuracy), 4),
                "f1_score": round(float(f1_score), 4)
            }

        except Exception as e:
            results["classification"]["reason"] = str(e)

    return results


# =====================================
# MAIN PROCESSING
# =====================================

def main():

    if len(sys.argv) not in (3, 4):
        print("Usage: process_dataset.py <input_path> <output_path> [options_json]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    options = {
        "normalize_blanks": True,
        "remove_empty_rows": True,
        "remove_duplicates": True,
        "category_distribution": True,
        "grouped_aggregation": True,
        "numeric_correlation": True,
        "kmeans": True,
        "classification": True
    }
    if len(sys.argv) == 4:
        try:
            supplied_options = json.loads(sys.argv[3])
            if not isinstance(supplied_options, dict):
                raise ValueError("Options must be a JSON object.")
            options.update({key: bool(value) for key, value in supplied_options.items() if key in options})
        except (json.JSONDecodeError, ValueError) as error:
            print("Invalid processing options:", str(error))
            sys.exit(1)

    spark = SparkSession.builder \
        .appName("CloudDataAnalytics-Processing") \
        .getOrCreate()

    try:

        # Read dataset
        file_path = input_path.lower()

        if file_path.endswith(".csv"):
            df = spark.read \
                .option("header", True) \
                .option("inferSchema", True) \
                .option("nullValue", "") \
                .csv(input_path)

        elif file_path.endswith(".json"):
            df = spark.read \
                .option("multiline", True) \
                .json(input_path)

        else:
            df = spark.read.parquet(input_path)

        # Initial inspection
        total_rows = df.count()
        total_columns = len(df.columns)

        print("\n========== DATASET INSPECTION ==========")
        print("Original Rows:", total_rows)
        print("Columns:", total_columns)
        print("Column Names:", df.columns)

        print("\n========== SCHEMA ==========")
        df.printSchema()

        # Normalize blank text values to null
        inspected_df = df

        for field in inspected_df.schema.fields:

            if options["normalize_blanks"] and field.dataType.simpleString() == "string":

                inspected_df = inspected_df.withColumn(
                    field.name,
                    when(
                        trim(col(f"`{field.name}`")) == "",
                        None
                    ).otherwise(col(f"`{field.name}`"))
                )

        # Calculate null and distinct values
        print("\n========== DATA MEASURES ==========")

        expressions = []

        for i, column_name in enumerate(inspected_df.columns):

            column = col(f"`{column_name}`")

            expressions.append(
                count(
                    when(column.isNull(), 1)
                ).alias(f"null_{i}")
            )

            expressions.append(
                countDistinct(column).alias(f"distinct_{i}")
            )

        measures = inspected_df.agg(*expressions).first().asDict()

        column_statistics = []

        for i, column_name in enumerate(inspected_df.columns):

            null_count = measures[f"null_{i}"]

            null_percentage = (
                round((null_count / total_rows) * 100, 2)
                if total_rows else 0
            )

            column_statistics.append({
                "column": column_name,
                "data_type": inspected_df.schema[column_name].dataType.simpleString(),
                "null_count": null_count,
                "null_percentage": null_percentage,
                "distinct_count": measures[f"distinct_{i}"]
            })

        print("Total Rows:", total_rows)
        print("Total Columns:", total_columns)
        print("Column Statistics:")
        print(json.dumps(
            column_statistics,
            ensure_ascii=False,
            default=str
        ))

        # =====================================
        # DESCRIPTIVE STATISTICS
        # =====================================

        print("\n========== DESCRIPTIVE STATISTICS ==========")

        numeric_columns = [
            field.name
            for field in inspected_df.schema.fields
            if isinstance(field.dataType, NumericType)
        ]

        descriptive_statistics = []

        if numeric_columns:

            stat_expressions = []

            for i, column_name in enumerate(numeric_columns):

                column = col(f"`{column_name}`")

                stat_expressions.extend([
                    count(column).alias(f"count_{i}"),
                    avg(column).alias(f"mean_{i}"),
                    stddev(column).alias(f"stddev_{i}"),
                    min(column).alias(f"min_{i}"),
                    max(column).alias(f"max_{i}")
                ])

            stat_results = inspected_df.agg(
                *stat_expressions
            ).first().asDict()

            for i, column_name in enumerate(numeric_columns):

                descriptive_statistics.append({
                    "column": column_name,
                    "count": stat_results[f"count_{i}"],
                    "mean": stat_results[f"mean_{i}"],
                    "stddev": stat_results[f"stddev_{i}"],
                    "min": stat_results[f"min_{i}"],
                    "max": stat_results[f"max_{i}"]
                })

        print(json.dumps(
            descriptive_statistics,
            ensure_ascii=False,
            default=str
        ))

        # Preview first 10 rows
        preview = [
            row.asDict(recursive=True)
            for row in inspected_df.limit(10).collect()
        ]

        # =====================================
        # DATA PREPARATION
        # =====================================

        clean_df = inspected_df

        applied_preparation_operations = []

        if options["normalize_blanks"]:
            applied_preparation_operations.append("Convert blank text values to NULL")

        if options["remove_empty_rows"]:
            clean_df = clean_df.na.drop(how="all")
            applied_preparation_operations.append("Remove completely empty rows")

        if options["remove_duplicates"]:
            clean_df = clean_df.dropDuplicates()
            applied_preparation_operations.append("Remove duplicate rows")

        # Final statistics
        clean_rows = clean_df.count()

        removed_rows = total_rows - clean_rows

        removal_percentage = (
            round((removed_rows / total_rows * 100), 2)
            if total_rows else 0
        )

        print("\n========== PROCESSING RESULTS ==========")
        print("Original Rows:", total_rows)
        print("Clean Rows:", clean_rows)
        print("Rows Removed:", removed_rows)
        print("Removal Percentage:", removal_percentage)

        # =====================================
        # DYNAMIC ANALYTICS
        # =====================================

        print("\n========== DYNAMIC ANALYTICS ==========")

        dynamic_analytics = generate_dynamic_analytics(
            clean_df,
            run_category=options["category_distribution"],
            run_grouped=options["grouped_aggregation"],
            run_correlations=options["numeric_correlation"]
        )
                
        # =====================================
        # MACHINE LEARNING ANALYTICS
        # =====================================

        print("\n========== MACHINE LEARNING ANALYTICS ==========")

        ml_analytics = generate_ml_analytics(
            clean_df,
            run_kmeans=options["kmeans"],
            run_classification=options["classification"]
        )

        print(json.dumps(
            ml_analytics,
            ensure_ascii=False,
            default=str
        ))

        print(json.dumps(
            dynamic_analytics,
            ensure_ascii=False,
            default=str
        ))

        # Save cleaned dataset
        clean_df.write \
            .mode("overwrite") \
            .parquet(output_path)

        # =====================================
        # DATASET SUMMARY
        # =====================================

        summary = {
            "original_rows": total_rows,
            "total_columns": total_columns,
            "column_names": df.columns,
            "column_statistics": column_statistics,
            "descriptive_statistics": descriptive_statistics,
            "dynamic_analytics": dynamic_analytics,
            "ml_analytics": ml_analytics,
            "preview": preview,
            "clean_rows": clean_rows,
            "removed_rows": removed_rows,
            "removal_percentage": removal_percentage,
            "preparation_operations": applied_preparation_operations,
            "selected_operations": options,
            "output_path": output_path
        }

        # Save summary to cloud storage
        summary_path = output_path.rstrip("/") + "_summary"

        summary_json = json.dumps(
            summary,
            ensure_ascii=False,
            default=str,
            allow_nan=False
        )

        spark.createDataFrame(
            [(summary_json,)],
            ["value"]
        ).coalesce(1).write \
            .mode("overwrite") \
            .text(summary_path)

        print("\n========== SUMMARY ==========")
        print("SUMMARY_PATH:", summary_path)
        print("SUMMARY_JSON:", summary_json)

        print("\nPROCESSING SUCCESSFUL")
        print("OUTPUT PATH:", output_path)

    except Exception as e:

        print("\nPROCESSING ERROR:", str(e))
        sys.exit(1)

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
