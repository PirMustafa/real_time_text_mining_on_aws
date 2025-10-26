# glue_reddit_transform.py
import sys, re
from datetime import datetime, timezone
from awsglue.utils import getResolvedOptions
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.context import SparkContext
from pyspark.sql import functions as F, types as T

args = getResolvedOptions(sys.argv, ["JOB_NAME", "RAW_S3", "PROC_S3"])
RAW_S3  = args["RAW_S3"]         # e.g. s3://reddit-data-mining-bucket/raw-data/
PROC_S3 = args["PROC_S3"]        # e.g. s3://reddit-data-mining-bucket/processed-data/

sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(args["JOB_NAME"], args)

# ---------- UDFs ----------
@F.udf(T.StringType())
def normalize_text(s):
    if s is None:
        return None
    s = s.lower()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)                     # URLs
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)                   # markdown links
    s = re.sub(r"&[a-z]+;", " ", s)                                   # html entities
    s = re.sub(r"[^a-z0-9\.\,\!\?\:\;\-\(\)\[\]\s']", " ", s)         # whitelist
    s = re.sub(r"\s+", " ", s).strip()
    return s

@F.udf(T.TimestampType())
def to_ts(utc):
    try:
        return datetime.fromtimestamp(float(utc), tz=timezone.utc)
    except Exception:
        return None

@F.udf(T.StringType())
def to_dt(utc):
    try:
        return datetime.fromtimestamp(float(utc), tz=timezone.utc).strftime("%Y-%m-%d")
    except Exception:
        return None

# ---------- Read raw ----------
raw = spark.read.json(RAW_S3)  # recursive over the prefix

# ---------- Normalize/select ----------
df = (
    raw
    .withColumn("id", F.col("id").cast(T.StringType()))
    .withColumn("title_raw", F.col("title").cast(T.StringType()))
    .withColumn("text_raw",  F.coalesce(F.col("text"), F.col("selftext")).cast(T.StringType()))
    .withColumn("subreddit", F.lower(F.col("subreddit").cast(T.StringType())))
    .withColumn("created_utc", F.col("created_utc").cast(T.DoubleType()))
    .withColumn("score", F.col("score").cast(T.IntegerType()))
    .withColumn("num_comments", F.col("num_comments").cast(T.IntegerType()))
    .withColumn("url", F.col("url").cast(T.StringType()))
    .withColumn("ingested_at_utc", F.current_timestamp())
    .withColumn("created_ts", to_ts(F.col("created_utc")))
    .withColumn("dt", to_dt(F.col("created_utc")))
    .withColumn("title", normalize_text(F.col("title_raw")))
    .withColumn("text",  normalize_text(F.col("text_raw")))
)

df_clean = (
    df.filter(F.col("id").isNotNull() & F.col("subreddit").isNotNull() & F.col("dt").isNotNull())
      .dropDuplicates(["id"])
)

split_ws = F.udf(lambda s: s.split() if s else [], T.ArrayType(T.StringType()))
df_feat = (
    df_clean
      .withColumn("title_len_tokens", F.size(split_ws(F.col("title"))))
      .withColumn("text_len_tokens",  F.size(split_ws(F.col("text"))))
)

# ---------- Write partitioned parquet ----------
(
  df_feat
    .repartition("dt","subreddit")
    .write.mode("append")
    .partitionBy("dt","subreddit")
    .option("compression","snappy")
    .parquet(PROC_S3)
)

job.commit()
