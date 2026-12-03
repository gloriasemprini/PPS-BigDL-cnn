import java.io.File
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.{CopyOnWriteArrayList, Executors, ScheduledFuture, TimeUnit}

import com.intel.analytics.bigdl.dllib.utils.Engine
import org.apache.log4j.{Level, Logger}
import org.apache.spark.sql.SparkSession
import org.opencv.core.Core

import scala.collection.JavaConverters._
import scala.concurrent.{ExecutionContext, Future}
import scala.util.control.NonFatal

/**
 * Controls the execution of the pipeline and notifies the GUI about events.
 * The GUI can start, cancel, or recover pipeline phases.
 * @param phase The current phase of the pipeline.
 * @param config The configuration for the pipeline execution.
 */
sealed trait PipelinePhase { def id: String; def label: String }
object PipelinePhase {
  case object Dataset extends PipelinePhase { val id = "dataset"; val label = "Dataset" }
  case object Preprocessing extends PipelinePhase { val id = "preprocessing"; val label = "Preprocessing" }
  case object Augmentation extends PipelinePhase { val id = "augmentation"; val label = "Augmentation" }
  case object Split extends PipelinePhase { val id = "split"; val label = "Split" }
  case object Training extends PipelinePhase { val id = "training"; val label = "Training" }
  case object Evaluation extends PipelinePhase { val id = "evaluation"; val label = "Evaluation" }

  val all: Vector[PipelinePhase] = Vector(Dataset, Preprocessing, Augmentation, Split, Training, Evaluation)
}
/**
 * Events emitted by the pipeline controller to notify the GUI about the progress and results of each phase.
 * The GUI can listen to these events and update the user interface accordingly.
 * @param phase The phase of the pipeline that emitted the event.
 */
sealed trait PipelineEvent { def phase: PipelinePhase }
case class PipelineStarted(phase: PipelinePhase) extends PipelineEvent
case class PipelineMessage(phase: PipelinePhase, message: String, warning: Boolean = false) extends PipelineEvent
case class PipelineElapsed(phase: PipelinePhase, seconds: Long) extends PipelineEvent
case class PipelineTrainingProgress(
    phase: PipelinePhase,
    epoch: Int,
    totalEpochs: Int,
    batch: Int,
    totalBatches: Int,
    appendToLog: Boolean
) extends PipelineEvent

sealed trait TrainingMetric
object TrainingMetric {
  case object Loss extends TrainingMetric
  case object ValidationAccuracy extends TrainingMetric
}

/**
 * Represents a training metric (loss or validation accuracy) for a specific epoch during the training phase.
 * @param phase The phase of the pipeline that emitted the event (should be Training).
 * @param metric The type of training metric (Loss or ValidationAccuracy).
 * @param epoch The epoch number for which the metric is reported.
 * @param value The value of the training metric for the specified epoch.
 */
case class PipelineTrainingMetric(
    phase: PipelinePhase,
    metric: TrainingMetric,
    epoch: Int,
    value: Double
) extends PipelineEvent

/**
 * Represents the accuracy of a specific class during the evaluation phase,
 * including the number of correct predictions, total predictions, and percentage accuracy.
 * @param className The name of the class for which accuracy is reported.
 * @param correct The number of correct predictions for the class.
 * @param total The total number of predictions for the class.
 * @param percentage The percentage accuracy for the class (correct / total * 100).
 */
case class ClassAccuracy(className: String, correct: Int, total: Int, percentage: Double)
case class PipelineClassAccuracies(
    phase: PipelinePhase,
    overallPercentage: Double,
    values: Vector[ClassAccuracy]
) extends PipelineEvent

/**
 * Represents the confusion matrix for a specific phase of the pipeline,
 * including the class names and the corresponding values in a 2D vector.
 * @param phase The phase of the pipeline that emitted the event (should be Evaluation).
 * @param classNames The names of the classes in the confusion matrix.
 * @param values A 2D vector representing the confusion matrix values, where each row corresponds
 */
case class PipelineConfusionMatrix(
    phase: PipelinePhase,
    classNames: Vector[String],
    values: Vector[Vector[Int]]
) extends PipelineEvent

/**
 * Represents the completion of a specific phase of the pipeline,
 * including the total time taken for the phase and the result message.
 * @param phase The phase of the pipeline that completed.
 * @param seconds The total time taken for the phase in seconds.
 * @param result A message describing the result of the completed phase.
 */
case class PipelineCompleted(
    phase: PipelinePhase,
    seconds: Long,
    result: String
) extends PipelineEvent

/**
 * Represents the failure of a specific phase of the pipeline,
 * including the total time taken for the phase and the cause of the failure.
 * @param phase The phase of the pipeline that failed.
 * @param seconds The total time taken for the phase in seconds before failure.
 * @param cause The Throwable that caused the failure of the phase.
 */
case class PipelineFailed(
    phase: PipelinePhase,
    seconds: Long,
    cause: Throwable
) extends PipelineEvent

/**
 * Represents the cancellation of a specific phase of the pipeline,
 * including the total time taken for the phase before cancellation.
 * @param phase The phase of the pipeline that was cancelled.
 * @param seconds The total time taken for the phase in seconds before cancellation.
 */
case class PipelineCancelled(
    phase: PipelinePhase,
    seconds: Long
) extends PipelineEvent

/**
 * The PipelineController class manages the execution of the pipeline phases and notifies the GUI about events.
 * It allows starting, cancelling, and recovering pipeline phases while ensuring proper resource management.
 */
class PipelineController {
  private val listeners = new CopyOnWriteArrayList[PipelineEvent => Unit]()
  private val workerExecutor = Executors.newSingleThreadExecutor { runnable =>
    val thread = new Thread(runnable, "pps-pipeline-worker")
    thread.setDaemon(true)
    thread
  }
  private val clockExecutor = Executors.newSingleThreadScheduledExecutor { runnable =>
    val thread = new Thread(runnable, "pps-pipeline-clock")
    thread.setDaemon(true)
    thread
  }
  private implicit val executionContext: ExecutionContext = ExecutionContext.fromExecutor(workerExecutor)
  private val cancellationRequested = new AtomicBoolean(false)

  @volatile private var sparkSession: Option[SparkSession] = None
  @volatile private var activePhase: Option[PipelinePhase] = None
  @volatile private var activeJobGroup: Option[String] = None
  @volatile private var activeClock: Option[ScheduledFuture[_]] = None
  private val pipelineState = new PipelineDataState

  def addListener(listener: PipelineEvent => Unit): Unit = listeners.add(listener)
  def removeListener(listener: PipelineEvent => Unit): Unit = listeners.remove(listener)
  def isRunning: Boolean = activePhase.nonEmpty
  def recoverableCompletedPhases: Vector[PipelinePhase] = PipelineStateStore.loadValidated()

  /**
   * Starts the execution of a specific phase of the pipeline with the provided configuration.
   * If another phase is already running, it returns false and does not start the new phase.
   * @param phase The phase of the pipeline to start.
   * @param config The configuration for the pipeline execution.
   * @return true if the phase was started successfully, false if another phase is already running.
   */
  def start(phase: PipelinePhase, config: PipelineConfig): Boolean = synchronized {
    if (activePhase.nonEmpty) return false

    activePhase = Some(phase)
    cancellationRequested.set(false)
    val startedAt = System.nanoTime()
    publish(PipelineStarted(phase))
    activeClock = Some(clockExecutor.scheduleAtFixedRate(
      new Runnable {
        override def run(): Unit = publish(PipelineElapsed(phase, elapsedSeconds(startedAt)))
      },
      1,
      1,
      TimeUnit.SECONDS
    ))

    Future {
      try {
        val spark = ensureSpark()
        val jobGroup = s"gui-${phase.id}-${System.currentTimeMillis()}"
        activeJobGroup = Some(jobGroup)
        spark.sparkContext.setJobGroup(jobGroup, s"GUI: ${phase.label}", interruptOnCancel = true)
        PipelineStateStore.markStarted(phase)
        createIncompleteMarker(phase)
        try {
          val result = execute(phase, config, spark)
          if (cancellationRequested.get()) PipelineCancelled(phase, elapsedSeconds(startedAt))
          else {
            PipelineStateStore.markCompleted(phase)
            removeIncompleteMarker(phase)
            PipelineCompleted(phase, elapsedSeconds(startedAt), result)
          }
        } finally {
          spark.sparkContext.clearJobGroup()
          activeJobGroup = None
        }
      } catch {
        case error: InterruptedException => PipelineCancelled(phase, elapsedSeconds(startedAt))
        case NonFatal(error) if cancellationRequested.get() => PipelineCancelled(phase, elapsedSeconds(startedAt))
        case NonFatal(error) => PipelineFailed(phase, elapsedSeconds(startedAt), error)
      }
    }.foreach { terminalEvent =>
      synchronized {
        activeClock.foreach(_.cancel(false))
        activeClock = None
        activePhase = None
      }
      publish(terminalEvent)
    }
    true
  }

  /**
   * Cancels the execution of the currently running phase, if any.
   */
  def cancel(): Unit = synchronized {
    activePhase.foreach { phase =>
      cancellationRequested.set(true)
      publish(PipelineMessage(phase, "Cancellation requested: waiting for the current operation to finish."))
      for {
        spark <- sparkSession
        jobGroup <- activeJobGroup
      } spark.sparkContext.cancelJobGroup(jobGroup)
    }
  }

  /**
   * Shuts down the pipeline controller, releasing resources and stopping the Spark session if it was created.
   * This method should be called when the application is closing or when the pipeline controller is no longer needed.
   */
  def shutdown(): Unit = {
    cancel()
    pipelineState.release()
    sparkSession.foreach(_.stop())
    workerExecutor.shutdownNow()
    clockExecutor.shutdownNow()
  }

  /**
   * Executes the specified phase of the pipeline using the provided configuration and Spark session.
   * It uses the appropriate adapter for the phase to perform the execution and returns a result message.
   * @param phase The phase of the pipeline to execute.
   * @param config The configuration for the pipeline execution.
   * @param spark The Spark session to use for execution.
   * @return A result message indicating the outcome of the execution.
   */
  private def execute(phase: PipelinePhase, config: PipelineConfig, spark: SparkSession): String = {
    val adapter = PipelineStageAdapters.forPhase(phase)
    adapter.execute(
      PipelineStageContext(
        spark = spark,
        config = config,
        state = pipelineState,
        emit = publish,
        checkCancelled = () => checkCancelled(),
        ensureBigDl = () => ensureBigDl(),
        ensurePrerequisiteComplete = prerequisite => ensurePrerequisiteComplete(prerequisite)
      )
    )
  }

  /**
   * Returns the file path for the incomplete marker file for the specified phase.
   * The marker file is used to indicate that a phase has started but not completed.
   * @param phase The phase of the pipeline for which to get the marker file.
   * @return The File object representing the incomplete marker file for the specified phase.
   */
  private def markerFile(phase: PipelinePhase): File =
    new File(DatasetPaths.FINAL_CSV_OUTPUT_FOLDER, s".${phase.id}.incomplete")

  /**
   * Creates an incomplete marker file for the specified phase to indicate that the phase has started but not completed.
   * The marker file is created in the final CSV output folder with a name based on the phase ID.
   * @param phase The phase of the pipeline for which to create the incomplete marker file.
   */
  private def createIncompleteMarker(phase: PipelinePhase): Unit = {
    val marker = markerFile(phase)
    Option(marker.getParentFile).foreach(_.mkdirs())
    Files.write(
      marker.toPath,
      s"Stage ${phase.label} started but not completed.".getBytes(StandardCharsets.UTF_8)
    )
  }

  /**
   * Removes the incomplete marker file for the specified phase, indicating that the phase has completed successfully.
   * If the marker file does not exist, this method does nothing.
   * @param phase The phase of the pipeline for which to remove the incomplete marker file.
   */
  private def removeIncompleteMarker(phase: PipelinePhase): Unit =
    Files.deleteIfExists(markerFile(phase).toPath)

  /**
   * Ensures that the prerequisite phase for the specified phase has completed successfully.
   * If the prerequisite phase is incomplete or cancelled, an IllegalStateException is thrown.
   * @param phase The phase of the pipeline for which to check the prerequisite completion.
   */
  private def ensurePrerequisiteComplete(phase: PipelinePhase): Unit = {
    if (markerFile(phase).isFile) {
      throw new IllegalStateException(
        s"Stage ${phase.label} was cancelled or is incomplete. Run it again before continuing."
      )
    }
  }

  /**
   * Ensures that the Spark session is initialized and ready for use.
   * If the Spark session is not already created, it initializes a new Spark session with the specified configuration.
   * @return The initialized Spark session.
   */
  private def ensureSpark(): SparkSession = synchronized {
    sparkSession.getOrElse {
      Logger.getLogger("org").setLevel(Level.ERROR)
      val created = SparkSession.builder()
        .appName("PPS-GUI")
        .master(ParallelismSettings.sparkMaster)
        .config("spark.driver.memory", "16g")
        .config("spark.driver.maxResultSize", "4g")
        .config("spark.network.timeout", "10000s")
        .config("spark.executor.heartbeatInterval", "6000s")
        .config("spark.memory.offHeap.enabled", "true")
        .config("spark.memory.offHeap.size", "4g")
        .config("spark.serializer", "org.apache.spark.serializer.JavaSerializer")
        .getOrCreate()
      sparkSession = Some(created)
      created
    }
  }

  private var nativeLibrariesReady = false

  /**
   * Ensures that the required native libraries for BigDL and OpenCV are loaded and ready for use.
   * This method is synchronized to prevent concurrent loading of native libraries.
   * If the native libraries are not already loaded, it loads the OpenCV native library and initializes the BigDL engine.
   */
  private def ensureBigDl(): Unit = synchronized {
    if (!nativeLibrariesReady) {
      System.loadLibrary(Core.NATIVE_LIBRARY_NAME)
      Engine.init
      nativeLibrariesReady = true
    }
  }

  /**
   * Checks if the pipeline has been cancelled.
   * If the pipeline is cancelled, an InterruptedException is thrown.
   */
  private def checkCancelled(): Unit = {
    if (cancellationRequested.get()) throw new InterruptedException("Operazione annullata")
  }

  /**
   * Calculates the elapsed time in seconds since the specified start time.
   * @param startedAt The time when the operation started.
   * @return The elapsed time in seconds.
   */
  private def elapsedSeconds(startedAt: Long): Long = (System.nanoTime() - startedAt) / 1000000000L
  /**
   * Publishes a pipeline event to all registered listeners.
   * @param event The pipeline event to publish.
   */
  private def publish(event: PipelineEvent): Unit = listeners.asScala.foreach(listener => listener(event))
}
