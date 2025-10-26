# reddit_train_sentiment.py
# Glue 4.0, Python 3, Spark ML (no pretrained models)
import sys
from awsglue.utils import getResolvedOptions
from awsglue.context import GlueContext
from pyspark.context import SparkContext
from pyspark.sql import functions as F, types as T
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# ---- Arguments ----
args = getResolvedOptions(sys.argv, ["PROC_S3", "MODEL_S3"])
PROC_S3  = args["PROC_S3"]   # e.g., s3://reddit-data-mining-bucket/processed-data/
MODEL_S3 = args["MODEL_S3"]  # e.g., s3://reddit-data-mining-bucket/models/sentiment-v1/

# ---- Spark/Glue ----
sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session

# ---- Load processed parquet ----  
df = spark.read.parquet(PROC_S3).select(
    "id","title","text","score","dt","subreddit"
)

# ---- Build labels from your own data (no external supervision) ----
# Positive if score >= +5, Negative if score <= -1, ignore the rest
labeled = (
    df.withColumn("text_all", F.concat_ws(" ", F.col("title"), F.col("text")))
      .withColumn(
          "label",
          F.when(F.col("score") >= 5, F.lit(1.0))
           .when(F.col("score") <= -1, F.lit(0.0))
           .otherwise(F.lit(None).cast("double"))
      )
      .filter(F.col("label").isNotNull() & (F.length("text_all") > 10))
)

# ---- Train/test split ----
train, test = labeled.randomSplit([0.8, 0.2], seed=42)

# ---- Minimal custom stopwords (no pretrained lists) ----
custom_stop = [
    "the","a","an","and","or","but","if","then","this","that","to","of","for",
    "in","on","at","is","are","was","were","be","it","with","as","by","from",
    "we","you","they","i","he","she","them","his","her","our","your","their"
]

# ---- Feature pipeline ----
tok = RegexTokenizer(inputCol="text_all", outputCol="tokens", pattern="\\W+")
rmv = StopWordsRemover(inputCol="tokens", outputCol="tokens_sw", stopWords=custom_stop)
tf  = HashingTF(inputCol="tokens_sw", outputCol="tf", numFeatures=2**18)
idf = IDF(inputCol="tf", outputCol="features")

# ---- Handle class imbalance with weights ----
# Compute class priors and weight minority higher
class_counts = train.groupBy("label").count().collect()
counts = {int(r["label"]): r["count"] for r in class_counts}
pos = counts.get(1, 1)
neg = counts.get(0, 1)
# weight = total / (2 * class_count)
total = float(pos + neg)
w_pos = total / (2.0 * pos)
w_neg = total / (2.0 * neg)

train = train.withColumn(
    "weight",
    F.when(F.col("label") == 1.0, F.lit(w_pos)).otherwise(F.lit(w_neg))
)

clf = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    weightCol="weight",
    maxIter=80,
    regParam=0.001,
    elasticNetParam=0.0
)

pipe = Pipeline(stages=[tok, rmv, tf, idf, clf])
model = pipe.fit(train)

# ---- Evaluate (AUC) ----
pred = model.transform(test)
auc_eval = BinaryClassificationEvaluator(rawPredictionCol="rawPrediction", labelCol="label")
auc = auc_eval.evaluate(pred)

# Additional simple metrics
tp = pred.filter("label=1.0 AND prediction=1.0").count()
tn = pred.filter("label=0.0 AND prediction=0.0").count()
fp = pred.filter("label=0.0 AND prediction=1.0").count()
fn = pred.filter("label=1.0 AND prediction=0.0").count()
total_eval = tp + tn + fp + fn
acc = (tp + tn) / total_eval if total_eval else 0.0

print(f"[METRIC] AUC={auc:.4f}  ACC={acc:.4f}  TP={tp} TN={tn} FP={fp} FN={fn}  (pos={pos}, neg={neg})")

# ---- Save model to S3 ----
# ---- Save model to S3 (with explicit commit) ----
try:
    print(f"[INFO] Saving model to {MODEL_S3}")
    model.write().overwrite().save(MODEL_S3)
    spark.catalog.clearCache()
    spark.stop()
    print(f"[DONE] Model successfully saved to {MODEL_S3}")
except Exception as e:
    print(f"[ERROR] Failed to save model: {e}")
