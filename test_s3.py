from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("S3ConnectionTest") \
    .getOrCreate()

path = "s3a://cpds-2026-2005-176442024878-eu-north-1-an/datasets/processed/online_retail.parquet"

df = spark.read.parquet(path)

print("S3 CONNECTION SUCCESSFUL")
print("Total Rows:", df.count())
df.printSchema()

spark.stop()
