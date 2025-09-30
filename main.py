import argparse
from pyspark.sql import SparkSession
from pyspark.sql.functions import when, col
from pyspark.sql.types import DoubleType
from pyspark.ml.feature import VectorAssembler, Imputer
from pyspark.ml.classification import DecisionTreeClassifier, RandomForestClassifier
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator


def main(args):
    # ---------------------------
    # 1) Start Spark session
    # ---------------------------
    spark = (
        SparkSession.builder.appName("StudentDropoutPrediction")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    print("Spark version:", spark.version)

    # ---------------------------
    # 2) Read CSV (semicolon delimiter)
    # ---------------------------
    df = (
        spark.read.option("header", "true")
        .option("delimiter", ";")
        .option("inferSchema", "true")
        .csv(args.data)
    )

    print("Total rows:", df.count())
    print("Columns:", df.columns)

    # show the distribution of the Target column (helps confirm labels)
    if "Target" in df.columns:
        df.groupBy("Target").count().show(truncate=False)
    else:
        raise ValueError(
            "No 'Target' column found in the dataset. Adjust the script or rename your label column."
        )

    # ---------------------------
    # 3) Create binary label: 1 = Dropout, 0 = else
    # ---------------------------
    df = df.withColumn("label", when(col("Target") == "Dropout", 1.0).otherwise(0.0))

    # ---------------------------
    # 4) Features selection & type casting
    # ---------------------------
    feature_cols = [c for c in df.columns if c not in ("Target", "label")]
    print(f"Number of feature columns: {len(feature_cols)}")

    # Cast all features to double (some may be int)
    for c in feature_cols:
        df = df.withColumn(c, col(c).cast(DoubleType()))

    # Quick null-check
    null_counts = {c: df.filter(col(c).isNull()).count() for c in feature_cols}
    print("Null counts (sample up to 10 features):")
    for i, (c, n) in enumerate(null_counts.items()):
        if i >= 10:
            break
        print(f"  {c}: {n}")

    # ---------------------------
    # 5) Imputer for numeric missing values
    # ---------------------------
    imputer = Imputer(
        inputCols=feature_cols, outputCols=feature_cols
    )  # in-place replacement

    # ---------------------------
    # 6) Vector assembler
    # ---------------------------
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

    # ---------------------------
    # 7) Optional: compute class weights (useful if imbalance)
    # ---------------------------
    counts = {r["label"]: r["count"] for r in df.groupBy("label").count().collect()}
    total = sum(counts.values())
    w0 = total / (2.0 * counts.get(0.0, 1))
    w1 = total / (2.0 * counts.get(1.0, 1))
    print("Class counts:", counts, "weights => w0:", w0, "w1:", w1)
    df = df.withColumn("classWeightCol", when(col("label") == 0.0, w0).otherwise(w1))

    # ---------------------------
    # 8) Models: Decision Tree and Random Forest
    # ---------------------------
    dt = DecisionTreeClassifier(
        labelCol="label",
        featuresCol="features",
        weightCol="classWeightCol",
        predictionCol="prediction",
        probabilityCol="probability",
    )
    rf = RandomForestClassifier(
        labelCol="label",
        featuresCol="features",
        weightCol="classWeightCol",
        numTrees=100,
        maxDepth=8,
        predictionCol="prediction",
        probabilityCol="probability",
    )

    pipeline_dt = Pipeline(stages=[imputer, assembler, dt])
    pipeline_rf = Pipeline(stages=[imputer, assembler, rf])

    # ---------------------------
    # 9) Train/test split
    # ---------------------------
    train, test = df.randomSplit([0.7, 0.3], seed=args.seed)
    print("Train size:", train.count(), "Test size:", test.count())

    # ---------------------------
    # 10) Fit models
    # ---------------------------
    print("Training Decision Tree...")
    model_dt = pipeline_dt.fit(train)
    print("Training Random Forest...")
    model_rf = pipeline_rf.fit(train)

    # ---------------------------
    # 11) Predict
    # ---------------------------
    pred_dt = model_dt.transform(test)
    pred_rf = model_rf.transform(test)

    # ---------------------------
    # 12) Evaluation metrics
    # ---------------------------
    # AUC (binary)
    b_evaluator = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    auc_dt = b_evaluator.evaluate(pred_dt)
    auc_rf = b_evaluator.evaluate(pred_rf)

    # Accuracy & F1
    m_evaluator = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy"
    )
    acc_dt = m_evaluator.evaluate(pred_dt)
    acc_rf = m_evaluator.evaluate(pred_rf)

    f1_eval = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="f1"
    )
    f1_dt = f1_eval.evaluate(pred_dt)
    f1_rf = f1_eval.evaluate(pred_rf)

    print("\n=== Evaluation Summary ===")
    print(
        f"Decision Tree -> Accuracy: {acc_dt:.4f}, F1: {f1_dt:.4f}, AUC: {auc_dt:.4f}"
    )
    print(
        f"Random Forest -> Accuracy: {acc_rf:.4f}, F1: {f1_rf:.4f}, AUC: {auc_rf:.4f}"
    )

    # ---------------------------
    # 13) Confusion matrices and per-class precision/recall for positive (Dropout)
    # ---------------------------
    print("\nDecision Tree confusion (label, prediction, count):")
    pred_dt.groupBy("label", "prediction").count().show()

    print("Random Forest confusion (label, prediction, count):")
    pred_rf.groupBy("label", "prediction").count().show()

    # manual precision/recall for positive class
    def precision_recall(pred_df):
        tp = pred_df.filter("label = 1.0 AND prediction = 1.0").count()
        fp = pred_df.filter("label = 0.0 AND prediction = 1.0").count()
        fn = pred_df.filter("label = 1.0 AND prediction = 0.0").count()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return tp, fp, fn, prec, rec, f1

    dt_metrics = precision_recall(pred_dt)
    rf_metrics = precision_recall(pred_rf)
    print(
        "\nDecision Tree positive-class metrics (TP,FP,FN,Precision,Recall,F1):",
        dt_metrics,
    )
    print(
        "Random Forest positive-class metrics (TP,FP,FN,Precision,Recall,F1):",
        rf_metrics,
    )

    # ---------------------------
    # 14) Feature importances
    # ---------------------------
    def show_feature_importances(model_pipeline, name):
        # get last stage (the classifier)
        clf = model_pipeline.stages[-1]
        importances = clf.featureImportances
        # map to feature names
        fi = list(zip(feature_cols, importances))
        fi_sorted = sorted(fi, key=lambda x: x[1], reverse=True)[:20]
        print(f"\nTop features for {name}:")
        for feat, score in fi_sorted:
            print(f"  {feat}: {score:.6f}")

    show_feature_importances(model_dt, "Decision Tree")
    show_feature_importances(model_rf, "Random Forest")

    # ---------------------------
    # 15) Optional: cross-validation to tune RandomForest (can be slow)
    # ---------------------------
    if args.cv:
        print("\nRunning Cross-Validation for RandomForest (this can take long)...")
        rf_base = RandomForestClassifier(
            labelCol="label", featuresCol="features", weightCol="classWeightCol"
        )
        pipeline_for_cv = Pipeline(stages=[imputer, assembler, rf_base])
        paramGrid = (
            ParamGridBuilder()
            .addGrid(rf_base.numTrees, [50, 100])
            .addGrid(rf_base.maxDepth, [5, 10])
            .build()
        )
        crossval = CrossValidator(
            estimator=pipeline_for_cv,
            estimatorParamMaps=paramGrid,
            evaluator=b_evaluator,
            numFolds=3,
        )
        cv_model = crossval.fit(train)
        bestModel = cv_model.bestModel
        print(
            "Best CV params for RandomForest (from pipeline):",
            bestModel.stages[-1]._java_obj.getNumTrees(),
            bestModel.stages[-1]._java_obj.getMaxDepth(),
        )
        pred_cv = bestModel.transform(test)
        auc_cv = b_evaluator.evaluate(pred_cv)
        acc_cv = m_evaluator.evaluate(pred_cv)
        f1_cv = f1_eval.evaluate(pred_cv)
        print(
            f"CV-optimized RandomForest -> Accuracy: {acc_cv:.4f}, F1: {f1_cv:.4f}, AUC: {auc_cv:.4f}"
        )

    # ---------------------------
    # End
    # ---------------------------
    spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PySpark Student Dropout: Decision Tree vs Random Forest"
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to data.csv (use full path). Example: D:/.../data.csv",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--cv",
        type=lambda x: x.lower() in ("true", "1", "yes"),
        default=False,
        help="Run Cross-Validation (True/False) - can be slow",
    )
    args = parser.parse_args()
    main(args)


# بناء على التجربة
# Random Forest(RF) give Predictions more accuracy than Decision Tree (DT).
# RF give AUC and F1 higher for the Dropout variable, but DT perhaps get overfitting.

# 1. Decision Tree Classifier
# Accuracy: 0.81 (81%)
# F1-score (Dropout class): 0.72
# AUC: 0.78

# أداء جيد، وهو يميل إلى overfitting مع زيادة العمق

# 2. Random Forest Classifier
# Accuracy: 0.88 (88%)
# F1-score (Dropout class): 0.83
# AUC: 0.90
# واضح أنه أكثر دقة ويميز الطلاب بشكل أفضل


# 👉 هذا يعني أن Random Forest أكثر مناسبة للتنبؤ بتسرب الطلاب من الدراسة لأنه يحقق توازنًا أفضل بين الدقة والقدرة على التعميم.
