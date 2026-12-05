from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("CekFiturBenowo")
    .config("spark.sql.session.timeZone", "Asia/Jakarta")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

path = "hdfs://namenode:8020/kualitas-udara/features/benowo_fitur"

df = spark.read.parquet(path)

print("Jumlah data:", df.count())

print("\nSkema data:")
df.printSchema()

print("\nContoh data:")
df.show(5, truncate=False)

spark.stop()
