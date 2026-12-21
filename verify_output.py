from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("VerifyCleanedDataset") \
    .getOrCreate()

path = "s3a://cpds-2026-2005-176442024878-eu-north-1-an/datasets/test-cleaned-v2/"

try:
    df = spark.read.parquet(path)

    print("\n========== VERIFICATION ==========")
    print("Rows:", df.count())
    print("Columns:", len(df.columns))
    print("Schema:")
    df.printSchema()

    print("VERIFICATION SUCCESSFUL")

finally:
    spark.stop()
