import java.io.File

import com.intel.analytics.bigdl.dllib.feature.dataset.Sample
import com.intel.analytics.bigdl.dllib.nn.ClassNLLCriterion
import com.intel.analytics.bigdl.dllib.nn.Module
import com.intel.analytics.bigdl.dllib.nn.abstractnn.Activity
import com.intel.analytics.bigdl.dllib.optim._
import com.intel.analytics.bigdl.dllib.visualization.{TrainSummary, ValidationSummary}
import com.intel.analytics.bigdl.numeric.NumericFloat
import com.intel.analytics.bigdl.dllib.utils.Table
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.functions.{col, regexp_extract}
import org.apache.spark.sql.types.{IntegerType, StringType}
import org.apache.spark.sql.{DataFrame, SparkSession}

/*
 * Represents the accuracy of a specific class during the evaluation phase,
 * including the number of correct predictions, total predictions, and percentage accuracy.
 */
final class PipelineDataState {
  @volatile var preparedDf: Option[DataFrame] = None
  @volatile var augmentedDf: Option[DataFrame] = None

  /**
   * Releases any cached DataFrames to free up memory.
   * This method unpersists the prepared and augmented DataFrames if they are present.
   */
  def release(): Unit = {
    preparedDf.foreach(_.unpersist(false))
    augmentedDf.foreach(_.unpersist(false))
    preparedDf = None
    augmentedDf = None
  }
}

/**
  * Context object passed to each PipelineStageAdapter during execution,
  * providing access to SparkSession, configuration, state, and event emission.
  * @param spark The SparkSession used for data processing.
  * @param config The configuration settings for the pipeline.
  * @param state The shared state of the pipeline, including prepared and augmented DataFrames.
  * @param emit Function to emit pipeline events to listeners.
  * @param checkCancelled Function to check if the pipeline execution has been cancelled.
  * @param ensureBigDl Function to ensure that BigDL and OpenCV native libraries are loaded and ready for use.
  * @param ensurePrerequisiteComplete Function to ensure that the prerequisite phase for the current phase has completed successfully.
  */
final case class PipelineStageContext(
    spark: SparkSession,
    config: PipelineConfig,
    state: PipelineDataState,
    emit: PipelineEvent => Unit,
    checkCancelled: () => Unit,
    ensureBigDl: () => Unit,
    ensurePrerequisiteComplete: PipelinePhase => Unit
) {
  /**
    * Emits a message event for the current phase, with an optional warning flag.
    * @param phase The current phase of the pipeline.
    * @param text The message text to emit.
    * @param warning Whether the message is a warning (default: false).
    */
  def message(phase: PipelinePhase, text: String, warning: Boolean = false): Unit =
    emit(PipelineMessage(phase, text, warning))
}

/**
  * Adapter interface for executing a specific phase of the pipeline.
  * Each adapter is responsible for implementing the logic of its corresponding phase.
  */
trait PipelineStageAdapter {
  /** @return The pipeline phase handled by this adapter. */
  def phase: PipelinePhase

  /**
   * Runs the phase using the shared pipeline context.
   * @param context The configuration, state, and callbacks available to the phase.
   * @return A message describing the result of the phase.
   */
  def execute(context: PipelineStageContext): String
}

/**
 * Trigger for monitoring training progress and emitting events at regular intervals.
 * @param totalEpochs The total number of epochs for training.
 * @param totalBatches The total number of batches per epoch.
 * @param emit Function to emit pipeline events to listeners.
 */
final class TrainingProgressTrigger(
    totalEpochs: Int,
    totalBatches: Int,
    emit: PipelineEvent => Unit
) extends Trigger {
  private var lastCompletedIteration = 0

  /**
   * Called at the end of each iteration during training.
   * Emits a PipelineTrainingProgress event if a new epoch or batch has been completed.
   * @param state The current state of the training process.
   * @return Always returns false to indicate that training should continue.
   */
  override def apply(state: Table): Boolean = synchronized {
    val completedIteration = math.max(0, state.getOrElse[Int]("neval", 1) - 1)
    if (completedIteration > 0 && completedIteration != lastCompletedIteration) {
      lastCompletedIteration = completedIteration
      val epoch = math.min(totalEpochs, ((completedIteration - 1) / totalBatches) + 1)
      val batch = ((completedIteration - 1) % totalBatches) + 1
      val logEvery = math.max(1, math.ceil(totalBatches.toDouble / 20.0).toInt)
      val appendToLog = batch == 1 || batch == totalBatches || batch % logEvery == 0
      emit(PipelineTrainingProgress(
        PipelinePhase.Training,
        epoch,
        totalEpochs,
        batch,
        totalBatches,
        appendToLog
      ))
    }
    false
  }
}

/**
 * Adapter for the Dataset phase of the pipeline.
 * Responsible for loading and cleaning metadata, filtering classes, and preparing the dataset.
 */
final class DatasetStageAdapter extends PipelineStageAdapter {
  override val phase: PipelinePhase = PipelinePhase.Dataset

  /**
   * Executes the dataset preparation phase, including loading and cleaning metadata,
   * filtering classes, and preparing the dataset for further processing.
   * @param context The context object providing access to SparkSession, configuration, state, and event emission.
   * @return A message indicating the result of the dataset preparation phase.
   */
  override def execute(context: PipelineStageContext): String = {
    context.message(phase, "Loading and cleaning metadata...")
    val cleanDf = DataframeLoader.getCleanDF(context.spark)
    context.checkCancelled()
    context.message(phase, "Filtering classes and copying selected images...")
    context.state.preparedDf.foreach(_.unpersist(false))
    val filtered = Analysis.filterArticleImages(
      context.spark,
      cleanDf,
      showSampleWindows = false
    ).persist()
    val count = filtered.count()
    context.state.preparedDf = Some(filtered)
    context.message(phase, "Filtered dataset CSV updated successfully.")
    s"Dataset prepared: $count filtered images."
  }
}

/**
 * Adapter for the Preprocessing phase of the pipeline.
 * Responsible for resizing images, aligning metadata, and organizing images by color.
 */
final class PreprocessingStageAdapter extends PipelineStageAdapter {
  override val phase: PipelinePhase = PipelinePhase.Preprocessing

  /**
   * Executes the preprocessing phase, including resizing images, aligning metadata with valid images,
   * and organizing processed images by color.
   * @param context The context object providing access to SparkSession, configuration, state, and event emission.
   * @return A message indicating the result of the preprocessing phase.
   */
  override def execute(context: PipelineStageContext): String = {
    context.ensurePrerequisiteComplete(PipelinePhase.Dataset)
    context.ensureBigDl()
    val filtered = context.state.preparedDf.getOrElse {
      context.message(phase, "Data not available in memory: rebuilding the filter.")
      val value = Analysis.filterArticleImages(
        context.spark,
        DataframeLoader.getCleanDF(context.spark),
        showSampleWindows = false
      ).persist()
      context.state.preparedDf = Some(value)
      value
    }
    context.checkCancelled()
    context.message(phase, s"Resizing images to ${Constants.IMAGE_SIZE}x${Constants.IMAGE_SIZE}...")
    val squared = ImagePreprocessing.resizeAndSaveImages(
      context.spark,
      DatasetPaths.FILTERED_IMG_FOLDER,
      DatasetPaths.SQUARED_IMG_FOLDER,
      Constants.IMAGE_SIZE,
      Constants.IMAGE_SIZE,
      (message, warning) => context.message(phase, message, warning)
    ).persist()

    val validIds = squared
      .withColumn("id_from_uri", regexp_extract(col("uri"), "\\/(\\d+)\\.(?:jpg|png)$", 1))
      .select("id_from_uri")
      .distinct()
    val aligned = filtered.join(
      validIds,
      filtered("id").cast(StringType) === validIds("id_from_uri"),
      "left_semi"
    ).persist()
    val count = aligned.count()
    context.message(phase, s"Aligned $count metadata records with valid images.")
    context.checkCancelled()
    context.message(phase, "Organising processed images by colour...")
    Analysis.saveImagesByColor(context.spark, aligned, DatasetPaths.SQUARED_IMG_FOLDER, DatasetPaths.COLOR_IMG_FOLDER)
    context.message(phase, "Colour organisation complete. Saving the CSV checkpoint...")
    DataSaver.saveDfAsSingleCsvDirectly(aligned, "checkpoint.csv", DatasetPaths.FINAL_CSV_OUTPUT_FOLDER)
    context.message(phase, "Preprocessing checkpoint saved successfully.")
    squared.unpersist(false)
    context.state.preparedDf.foreach(_.unpersist(false))
    context.state.preparedDf = Some(aligned)
    s"Preprocessing completed: $count valid images."
  }
}

/**
 * Adapter for the Augmentation phase of the pipeline.
 * Responsible for augmenting images to reach a target count per class.
 */
final class AugmentationStageAdapter extends PipelineStageAdapter {
  override val phase: PipelinePhase = PipelinePhase.Augmentation

  /**
   * Executes the augmentation phase, including augmenting images to reach a target count per class.
   * @param context The context object providing access to SparkSession, configuration, state, and event emission.
   * @return A message indicating the result of the augmentation phase.
   */
  override def execute(context: PipelineStageContext): String = {
    context.ensurePrerequisiteComplete(PipelinePhase.Preprocessing)
    val source = PipelineStageAdapterSupport.loadCsvOrFail(
      context.spark,
      "checkpoint.csv",
      "Run preprocessing first."
    )
    context.message(phase, s"Augmenting each class up to the target of ${Constants.TARGET_COUNT_ARTICLE} images...")
    context.state.augmentedDf.foreach(_.unpersist(false))
    val result = Analysis.augmentAndAnalyzeDataset(
      context.spark,
      source,
      performSplit = false
    ).persist()
    val count = result.count()
    context.state.augmentedDf = Some(result)
    context.message(phase, "Augmented metadata CSV updated successfully.")
    s"Augmentation completed: $count metadata records."
  }
}

/**
 * Adapter for the Split phase of the pipeline.
 * Responsible for splitting the dataset into training, validation, and test sets.
 */
final class SplitStageAdapter extends PipelineStageAdapter {
  override val phase: PipelinePhase = PipelinePhase.Split

  /**
   * Executes the dataset splitting phase, including splitting the dataset into training, validation, and test sets.
   * @param context The context object providing access to SparkSession, configuration, state, and event emission.
   * @return A message indicating the result of the dataset splitting phase.
   */
  override def execute(context: PipelineStageContext): String = {
    context.ensurePrerequisiteComplete(PipelinePhase.Augmentation)
    val source = context.state.augmentedDf.getOrElse {
      PipelineStageAdapterSupport.loadCsvOrFail(
        context.spark,
        "augmented_dataset_metadata.csv",
        "Run augmentation first."
      )
    }
    context.message(phase, "Creating training, validation and test sets...")
    Analysis.splitAndSaveDataset(context.spark, source)
    context.message(phase, "Training, validation and test CSV files updated successfully.")
    val counts = Seq("train", "validation", "test").map { name =>
      val dataframe = context.spark.read.option("header", "true")
        .csv(s"${DatasetPaths.FINAL_CSV_OUTPUT_FOLDER}${name}_dataset_metadata.csv")
      s"$name=${dataframe.count()}"
    }
    s"Split completed: ${counts.mkString(", ")}."
  }
}

/**
 * Adapter for the Training phase of the pipeline.
 * Responsible for training the image classification model using BigDL.
 */
final class TrainingStageAdapter extends PipelineStageAdapter {
  override val phase: PipelinePhase = PipelinePhase.Training

  /**
   * Executes the training phase, including loading the training and validation datasets,
   * training the image classification model using BigDL, and saving the trained model.
   * @param context The context object providing access to SparkSession, configuration, state, and event emission.
   * @return A message indicating the result of the training phase.
   */
  override def execute(context: PipelineStageContext): String = {
    context.ensurePrerequisiteComplete(PipelinePhase.Split)
    PipelineStageAdapterSupport.requireFolder("train", "Run the dataset split first.")
    PipelineStageAdapterSupport.requireFolder("validation", "Run the dataset split first.")
    context.ensureBigDl()
    context.message(phase, s"Preparing datasets (batch ${context.config.batchSize})...")
    val trainData = DatasetLoader.loadAndPrepareDataset(
      context.spark,
      DatasetPaths.datasetSplitPath("train"),
      context.config.batchSize
    )
    val trainingSamples = trainData.size()
    val totalBatches = math.max(
      1,
      math.ceil(trainingSamples.toDouble / context.config.batchSize.toDouble).toInt
    )
    val validationData = DatasetLoader.loadAndPrepareDataset(
      context.spark,
      DatasetPaths.datasetSplitPath("validation"),
      context.config.batchSize
    )
    context.checkCancelled()

    val model = ImageClassifierModel(Constants.NUM_CLASSES)
    val criterion = ClassNLLCriterion[Float]()
    val optimMethod = context.config.optimizerStrategy.create(context.config.optimizerSettings)
    val trainer = Optimizer(model, trainData, criterion)
    val summaryRunName = s"ImageClassification-${System.currentTimeMillis()}"
    var lossEpoch = 0
    var accuracyEpoch = 0
    var hasLoss = false
    var hasAccuracy = false
    val trainSummary = new TrainSummary(DatasetPaths.LOG_DIR, summaryRunName) {
      /**
       * Adds a scalar value to the training summary and emits a PipelineTrainingMetric event if the tag is "Loss".
       * @param tag The tag associated with the scalar value (e.g., "Loss").
       * @param value The scalar value to add to the summary.
       * @param step The current step (epoch or batch) for which the scalar value is recorded.
       * @return This TrainSummary instance for method chaining.
       */
      override def addScalar(tag: String, value: Float, step: Long): this.type = {
        super.addScalar(tag, value, step)
        if (tag == "Loss") {
          lossEpoch += 1
          if (java.lang.Float.isFinite(value)) {
            hasLoss = true
            context.emit(PipelineTrainingMetric(phase, TrainingMetric.Loss, lossEpoch, value.toDouble))
          }
        }
        this
      }
    }.setSummaryTrigger("Loss", Trigger.everyEpoch)
    val validationSummary = new ValidationSummary(DatasetPaths.LOG_DIR, summaryRunName) {
      /**
       * Adds a scalar value to the validation summary and emits a PipelineTrainingMetric event if the tag is "Top1Accuracy".
       * @param tag The tag associated with the scalar value (e.g., "Top1Accuracy").
       * @param value The scalar value to add to the summary.
       * @param step The current step (epoch or batch) for which the scalar value is recorded.
       * @return This ValidationSummary instance for method chaining.
       */
      override def addScalar(tag: String, value: Float, step: Long): this.type = {
        super.addScalar(tag, value, step)
        if (tag == "Top1Accuracy") {
          accuracyEpoch += 1
          if (java.lang.Float.isFinite(value)) {
            hasAccuracy = true
            context.emit(PipelineTrainingMetric(phase, TrainingMetric.ValidationAccuracy, accuracyEpoch, value.toDouble))
          }
        }
        this
      }
    }
    trainer.setOptimMethod(optimMethod)
    trainer.setTrainSummary(trainSummary)
    trainer.setValidationSummary(validationSummary)
    trainer.setValidation(Trigger.everyEpoch, validationData, Array(new Top1Accuracy[Float]()))
    val progressTrigger = new TrainingProgressTrigger(
      context.config.epochs,
      totalBatches,
      context.emit
    )
    trainer.setEndWhen(Trigger.or(progressTrigger, Trigger.maxEpoch(context.config.epochs)))
    context.message(
      phase,
      s"Training with ${context.config.optimizerStrategy.displayName}: ${context.config.epochs} epochs, " +
        s"$totalBatches batches per epoch (batch size ${context.config.batchSize})..."
    )
    try {
      trainer.optimize()
    } finally {
      trainSummary.close()
      validationSummary.close()
    }
    if (!hasLoss || !hasAccuracy) {
      context.message(
        phase,
        "Training completed, but one or more metric series are unavailable in the BigDL summaries.",
        warning = true
      )
    }
    new File(DatasetPaths.MODELS_DIR).mkdirs()
    model.saveModule(s"${DatasetPaths.MODELS_DIR}image_classifier.bigdl", overWrite = true)
    s"Training completed and model saved (${context.config.epochs} epochs)."
  }
}

/**
 * Adapter for the Evaluation phase of the pipeline.
 * Responsible for evaluating the trained model on the test set and calculating per-class accuracies.
 */
final class EvaluationStageAdapter extends PipelineStageAdapter {
  override val phase: PipelinePhase = PipelinePhase.Evaluation

  /**
   * Executes the evaluation phase, including loading the trained model and test set,
   * evaluating the model on the test set, calculating overall accuracy, per-class accuracy,
   * and generating a confusion matrix.
   * @param context The context object providing access to SparkSession, configuration, state, and event emission.
   * @return A message indicating the result of the evaluation phase.
   */
  override def execute(context: PipelineStageContext): String = {
    context.ensurePrerequisiteComplete(PipelinePhase.Training)
    val modelFile = new File(s"${DatasetPaths.MODELS_DIR}image_classifier.bigdl")
    PipelineExceptions.requireArtifactFile(modelFile, "Model not found: run training first.")
    PipelineStageAdapterSupport.requireFolder("test", "Test set not found: run the split first.")
    context.ensureBigDl()
    context.message(phase, "Loading the model and test set...")
    val model = Module.loadModule[Float](modelFile.getAbsolutePath)
    val testData = DatasetLoader.loadAndPrepareDataset(
      context.spark,
      DatasetPaths.datasetSplitPath("test"),
      context.config.batchSize
    )
    val results = model.evaluate(testData.data(train = false), Array(new Top1Accuracy[Float]()))
    val overallAccuracy = results.collectFirst {
      case (result, _: Top1Accuracy[Float]) =>
        result.asInstanceOf[AccuracyResult].result()._1.toDouble * 100.0
    }.getOrElse(0.0)

    context.message(phase, "Calculating accuracy for each class...")
    val testSamples: RDD[Sample[Float]] = for {
      miniBatch <- testData.data(train = false)
      inputTensor = miniBatch.getInput().toTensor[Float]
      targetTensor = miniBatch.getTarget().toTensor[Float]
      index <- 1 to miniBatch.size()
    } yield Sample(inputTensor.select(1, index), targetTensor.select(1, index))
    val predictions: RDD[Activity] = model.predict(testSamples)
    val predictionsAndLabels = predictions.zip(testSamples.map(_.label())).map {
      case (output, target) =>
        val predicted = output.toTensor[Float].max(1)._2.valueAt(1).toInt
        val actual = target.toTensor[Float].valueAt(1).toInt
        (predicted, actual)
    }.collect()

    val totals = Array.fill(Constants.NUM_CLASSES + 1)(0)
    val correct = Array.fill(Constants.NUM_CLASSES + 1)(0)
    val confusionMatrix = Array.fill(Constants.NUM_CLASSES, Constants.NUM_CLASSES)(0)
    predictionsAndLabels.foreach { case (predicted, actual) =>
      if (actual >= 1 && actual <= Constants.NUM_CLASSES) {
        totals(actual) += 1
        if (predicted == actual) correct(actual) += 1
        if (predicted >= 1 && predicted <= Constants.NUM_CLASSES) {
          confusionMatrix(actual - 1)(predicted - 1) += 1
        }
      }
    }
    val classValues = Constants.CLASSES.zipWithIndex.map { case (className, index) =>
      val classIndex = index + 1
      val percentage = if (totals(classIndex) == 0) 0.0
      else correct(classIndex).toDouble / totals(classIndex).toDouble * 100.0
      ClassAccuracy(className, correct(classIndex), totals(classIndex), percentage)
    }.toVector
    context.emit(PipelineClassAccuracies(phase, overallAccuracy, classValues))
    context.emit(PipelineConfusionMatrix(
      phase,
      Constants.CLASSES.toVector,
      confusionMatrix.map(_.toVector).toVector
    ))
    "Evaluation completed. Per-class results are available in the table."
  }
}

/*
 * Registry of all pipeline stage adapters, allowing lookup by phase.
 */
object PipelineStageAdapters {
  val all: Vector[PipelineStageAdapter] = Vector(
    new DatasetStageAdapter,
    new PreprocessingStageAdapter,
    new AugmentationStageAdapter,
    new SplitStageAdapter,
    new TrainingStageAdapter,
    new EvaluationStageAdapter
  )

  private val byPhase: Map[PipelinePhase, PipelineStageAdapter] =
    all.map(adapter => adapter.phase -> adapter).toMap

  /**
   * Retrieves the adapter for a specific pipeline phase.
   * Throws an exception if no adapter is registered for the given phase.
   * @param phase The pipeline phase for which to retrieve the adapter.
   * @return The corresponding PipelineStageAdapter for the specified phase.
   * @throws IllegalArgumentException if no adapter is registered for the given phase.
   */
  def forPhase(phase: PipelinePhase): PipelineStageAdapter =
    byPhase.getOrElse(phase, PipelineExceptions.missingAdapter(phase))
}

/**
 * Support object for the PipelineStageAdapter,
 * providing utility methods for loading data and checking prerequisites.
 */
private object PipelineStageAdapterSupport {
  /**
   * Loads a CSV file into a DataFrame.
   * @param spark The SparkSession to use for loading the data.
   * @param fileName The name of the CSV file to load.
   * @param hint A hint for error messages.
   * @return The loaded DataFrame.
   * @throws IllegalStateException if the file is not found.
   */
  def loadCsvOrFail(spark: SparkSession, fileName: String, hint: String): DataFrame = {
    val file = new File(DatasetPaths.FINAL_CSV_OUTPUT_FOLDER, fileName)
    PipelineExceptions.requireArtifactFile(file, s"File ${file.getAbsolutePath} not found. $hint")
    spark.read.option("header", "true").option("inferSchema", "true").csv(file.getAbsolutePath)
      .withColumn("id", col("id").cast(StringType))
      .withColumn("year", col("year").cast(IntegerType))
  }

  /**
   * Ensures that a specific folder exists.
   * @param name The name of the folder to check.
   * @param hint A hint for error messages.
   * @throws IllegalStateException if the folder is not found or is empty.
   */
  def requireFolder(name: String, hint: String): Unit = {
    val folder = new File(DatasetPaths.datasetSplitPath(name))
    PipelineExceptions.requireSplitDirectory(folder, hint)
  }
}
