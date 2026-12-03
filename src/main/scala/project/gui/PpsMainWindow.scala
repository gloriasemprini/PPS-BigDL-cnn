import scalafx.Includes._
import scalafx.application.Platform
import scalafx.beans.property.{ObjectProperty, StringProperty}
import scalafx.collections.ObservableBuffer
import scalafx.geometry.{Insets, Pos}
import scalafx.scene.control._
import scalafx.scene.chart.{CategoryAxis, LineChart, NumberAxis}
import javafx.scene.chart.XYChart
import scalafx.scene.image.{Image, ImageView}
import scalafx.scene.layout._
import scalafx.scene.paint.Color
import scalafx.scene.text.{Font, FontWeight}
import javafx.animation.{Animation => JfxAnimation, Interpolator => JfxInterpolator, TranslateTransition => JfxTranslateTransition}
import javafx.util.Duration

import java.io.File
import java.nio.file.{Files, Paths}

import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.Future
import scala.collection.mutable
import scala.util.{Failure, Success}
import scala.util.Try

class PpsMainWindow {
  private val All = "All"
  private val phases = Vector("Dataset", "Preprocessing", "Augmentation", "Split", "Training", "Evaluation")
  private var currentPhase = 0
  private var snapshot: Option[DatasetSnapshot] = None
  private val pipelineController = new PipelineController
  private val phaseStatuses = mutable.Map.empty[String, Label]
  private val phaseTimers = mutable.Map.empty[String, Label]
  private val phaseProgress = mutable.Map.empty[String, ProgressBar]
  private val phaseProgressAnimations = mutable.Map.empty[String, JfxTranslateTransition]
  private val phaseProgressContainers = mutable.Map.empty[String, StackPane]
  private val phaseProgressChunks = mutable.Map.empty[String, Region]
  private val phaseLogs = mutable.Map.empty[String, TextArea]
  private val phaseRunButtons = mutable.Map.empty[String, Button]
  private val phaseCancelButtons = mutable.Map.empty[String, Button]
  private val phaseResultGrids = mutable.Map.empty[String, TilePane]
  private val completedPhases = mutable.Set.empty[Int]
  private val recoveredPhases = mutable.Set.empty[Int]

  private val classAccuracyItems = ObservableBuffer.empty[ClassAccuracy]
  private val classAccuracyTable = new TableView[ClassAccuracy](classAccuracyItems) {
    fixedCellSize = 25
    prefHeight = Constants.NUM_CLASSES * fixedCellSize.value + 36
    minHeight = 110
    delegate.setColumnResizePolicy(javafx.scene.control.TableView.CONSTRAINED_RESIZE_POLICY)
    placeholder = new Label("Per-class results will appear after evaluation.")
    columns ++= Seq(
      new TableColumn[ClassAccuracy, String] {
        text = "Class"
        prefWidth = 180
        cellValueFactory = value => StringProperty(value.value.className)
      }.delegate,
      new TableColumn[ClassAccuracy, String] {
        text = "Correct / Total"
        prefWidth = 160
        cellValueFactory = value => StringProperty(s"${value.value.correct} / ${value.value.total}")
      }.delegate,
      new TableColumn[ClassAccuracy, String] {
        text = "Accuracy"
        prefWidth = 150
        cellValueFactory = value => StringProperty(f"${value.value.percentage}%.1f %%")
      }.delegate
    )
  }

  private val trainingLossSeries = new XYChart.Series[String, Number]()
  private val trainingAccuracySeries = new XYChart.Series[String, Number]()
  private val trainingLossChart = trainingChart(
    "Training loss",
    new NumberAxis {
      label = "Loss"
      forceZeroInRange = true
    },
    trainingLossSeries
  )
  private val trainingAccuracyChart = trainingChart(
    "Validation accuracy",
    new NumberAxis(0.0, 100.0, 20.0) {
      label = "Accuracy (%)"
      minorTickVisible = false
    },
    trainingAccuracySeries
  )
  trainingAccuracyChart.styleClass += "validation-accuracy-chart"

  private def trainingChart(chartTitle: String, valueAxis: NumberAxis, series: XYChart.Series[String, Number]): LineChart[String, Number] = {
    val epochAxis = new CategoryAxis { label = "Epoch" }
    val chart = new LineChart[String, Number](epochAxis, valueAxis) {
      title = chartTitle
      animated = false
      createSymbols = true
      legendVisible = false
      prefHeight = 255
      minHeight = 220
    }
    chart.delegate.getData.add(series)
    chart
  }

  private val confusionMatrixGrid = new GridPane {
    hgap = 2
    vgap = 1
    padding = Insets(5)
    children = new Label("The matrix will appear after evaluation.")
  }
  private val confusionMatrixLegend = new FlowPane {
    hgap = 12
    vgap = 4
    prefWrapLength = 480
  }
  private val confusionScaleMaximum = new Label("0")
  private val confusionScaleMiddle = new Label("0")
  private val confusionColourScale = new HBox {
    spacing = 5
    alignment = Pos.Center
    children = Seq(
      new Region {
        minWidth = 18
        prefWidth = 18
        maxWidth = 18
        styleClass.add("confusion-colour-scale")
      },
      new VBox {
        alignment = Pos.CenterLeft
        children = Seq(
          confusionScaleMaximum,
          new Region { VBox.setVgrow(this, Priority.Always) },
          confusionScaleMiddle,
          new Region { VBox.setVgrow(this, Priority.Always) },
          new Label("0")
        )
      }
    )
  }

  private val validBatchSizes = ParallelismSettings.validBatchSizes()
  private val defaultValidBatchSize = ParallelismSettings.validBatchSize(Constants.BATCH_SIZE)

  private val batchSizeCombo = new ComboBox[Int] {
    items = ObservableBuffer(validBatchSizes: _*)
    value = defaultValidBatchSize
    prefWidth = 110
  }
  private val evaluationBatchSizeCombo = new ComboBox[Int] {
    items = ObservableBuffer(validBatchSizes: _*)
    value = defaultValidBatchSize
    prefWidth = 110
  }
  private val epochsSpinner = new Spinner[Int](1, 1000, Constants.NUM_EPOCHS, 1) {
    editable = true
    prefWidth = 110
  }
  private val optimizerCombo = new ComboBox[OptimizerStrategy] {
    items = ObservableBuffer(OptimizerStrategies.all: _*)
    value = OptimizerStrategies.default
    prefWidth = 130
  }
  private val learningRateField = new TextField {
    text = "0.001"
    prefWidth = 110
  }

  private val articleTypeCombo = new ComboBox[String] {
    prefWidth = 210
    items = ObservableBuffer(All)
    value = All
  }

  private val colourCombo = new ComboBox[String] {
    prefWidth = 210
    items = ObservableBuffer(All)
    value = All
  }

  private val sampleSizeSpinner = new Spinner[Int](5, 50, 20, 5) {
    prefWidth = 110
    editable = true
  }

  private val statusLabel = new Label("Loading dataset resources...")
  private val totalLabel = new Label("Available images: -")
  private val warningCountLabel = new Label("Issues: 0")
  private val loadingIndicator = new ProgressIndicator {
    prefWidth = 28
    prefHeight = 28
  }

  private val sampleGrid = new TilePane {
    hgap = 12
    vgap = 12
    padding = Insets(12)
    prefColumns = 4
    tileAlignment = Pos.TopCenter
  }

  private val summaryItems = ObservableBuffer.empty[DatasetSummary]
  private val summaryTable = new TableView[DatasetSummary](summaryItems) {
    placeholder = new Label("No summary available")
    columns ++= Seq(
      new TableColumn[DatasetSummary, String] {
        text = "Type"
        prefWidth = 130
        cellValueFactory = value => StringProperty(value.value.articleType)
      }.delegate,
      new TableColumn[DatasetSummary, Number] {
        text = "Total"
        prefWidth = 75
        cellValueFactory = value => ObjectProperty[Number](value.value.total)
      }.delegate,
      new TableColumn[DatasetSummary, String] {
        text = "Predominant colour"
        prefWidth = 135
        cellValueFactory = value => StringProperty(value.value.predominantColour)
      }.delegate,
      new TableColumn[DatasetSummary, String] {
        text = "Colour distribution (top 5)"
        prefWidth = 340
        cellValueFactory = value => StringProperty(value.value.colourDistribution)
      }.delegate
    )
  }

  private val warningItems = ObservableBuffer.empty[DatasetWarning]
  private val warningPanels = mutable.ArrayBuffer.empty[TitledPane]

  private val phaseBox = new HBox {
    spacing = 8
    alignment = Pos.Center
    padding = Insets(14, 18, 14, 18)
    style = "-fx-background-color: #172033;"
  }

  private val contentHost = new StackPane {
    padding = Insets(14)
    minWidth = 1040
  }

  private val contentScroll = new ScrollPane {
    fitToWidth = true
    fitToHeight = true
    pannable = true
    hbarPolicy = ScrollPane.ScrollBarPolicy.AsNeeded
    vbarPolicy = ScrollPane.ScrollBarPolicy.AsNeeded
    content = contentHost
    style = "-fx-background-color: transparent; -fx-background: transparent;"
  }

  private val backButton = new Button("← Back") {
    disable = true
    onAction = _ => {
      if (currentPhase > 0) {
        currentPhase -= 1
        refreshPhase()
      }
    }
  }

  private val nextButton = new Button("Next →") {
    style = "-fx-background-color: #3f78bd; -fx-text-fill: #f2f6fa; -fx-font-weight: bold;"
    onAction = _ => {
      if (currentPhase < phases.size - 1) {
        currentPhase += 1
        refreshPhase()
      }
    }
  }

  val root: BorderPane = new BorderPane {
    top = phaseBox
    center = contentScroll
    bottom = new VBox {
      children = Seq(
        new HBox {
          alignment = Pos.CenterRight
          spacing = 12
          padding = Insets(12, 18, 12, 18)
          style = "-fx-background-color: #1c2430; -fx-border-color: #344152 transparent transparent transparent;"
          children = Seq(backButton, nextButton)
        }
      )
    }
  }

  initialise()

  /** Initializes the main window by setting up event listeners, recovering completed phases, and loading the dataset.
   * This method is called during the construction of the PpsMainWindow instance.
   */
  private def initialise(): Unit = {
    pipelineController.addListener(handlePipelineEvent)
    val recovered = pipelineController.recoverableCompletedPhases
    recoveredPhases ++= recovered.map(PipelinePhase.all.indexOf)
    completedPhases ++= recoveredPhases
    currentPhase = PipelinePhase.all.indices.find(index => !completedPhases.contains(index))
      .getOrElse(PipelinePhase.all.size - 1)
    refreshPhase()
    articleTypeCombo.value.onChange((_, _, _) => refreshDatasetView())
    colourCombo.value.onChange((_, _, _) => refreshDatasetView())
    sampleSizeSpinner.value.onChange((_, _, _) => refreshSamples())
    loadDataset()
  }

  /** Loads the dataset by invoking the DatasetExplorerService and updates the UI accordingly.
   * Displays a loading indicator while the dataset is being loaded, and handles success or failure cases.
   */
  private def loadDataset(): Unit = {
    loadingIndicator.visible = true
    statusLabel.text = "Reading styles.csv and checking images..."

    Future(DatasetExplorerService.load()).onComplete {
      case Success(loaded) => Platform.runLater {
        snapshot = Some(loaded)
        articleTypeCombo.items = ObservableBuffer((All +: loaded.articleTypes): _*)
        colourCombo.items = ObservableBuffer((All +: loaded.colours): _*)
        articleTypeCombo.value = All
        colourCombo.value = All
        warningItems.clear()
        warningItems ++= loaded.warnings
        refreshWarningPanelTitles()
        warningCountLabel.text = s"Issues: ${loaded.warnings.size}"
        totalLabel.text = s"Available images: ${loaded.items.size}"
        statusLabel.text = "Dataset ready to explore"
        loadingIndicator.visible = false
        refreshDatasetView()
      }
      case Failure(exception) => Platform.runLater {
        val warning = DatasetWarning(
          "Error",
          "Dataset",
          "Loading",
          DatasetPaths.RAW_DATA_PATH,
          Option(exception.getMessage).getOrElse(exception.getClass.getSimpleName)
        )
        warningItems.clear()
        warningItems += warning
        refreshWarningPanelTitles()
        statusLabel.text = "Unable to load the dataset"
        loadingIndicator.visible = false
      }
    }
  }

  /** Refreshes the phase navigation UI, including the phase indicators, back/next buttons, and the content displayed for the current phase.
   * This method is called whenever the current phase changes or when the application state is updated.
   */
  private def refreshPhase(): Unit = {
    phaseBox.children.clear()
    phases.zipWithIndex.foreach { case (name, index) =>
      val state = if (index < currentPhase) "✓" else if (index == currentPhase) "●" else "○"
      val label = new Label(s"$state  $name") {
        textFill = if (index <= currentPhase) Color.White else Color.web("#8d99ad")
        font = Font.font("System", if (index == currentPhase) FontWeight.Bold else FontWeight.Normal, 13.0)
        padding = Insets(7, 10, 7, 10)
        style = if (index == currentPhase) "-fx-background-color: #3f78bd; -fx-background-radius: 16;" else ""
      }
      phaseBox.children.add(label)
      if (index < phases.size - 1) {
        phaseBox.children.add(new Label("→") { textFill = Color.web("#8d99ad") }.delegate)
      }
    }

    backButton.disable = currentPhase == 0
    nextButton.disable = currentPhase == phases.size - 1 || !completedPhases.contains(currentPhase)
    contentHost.children.setAll(if (currentPhase == 0) datasetPane else operationPanes(currentPhase))
    phaseStatuses.get(PipelinePhase.all(currentPhase).id).foreach { status =>
      if (recoveredPhases.contains(currentPhase) && status.text.value == "Ready") {
        status.text = "Completed (restored)"
        phaseProgress.get(PipelinePhase.all(currentPhase).id).foreach(_.progress = 1.0)
        phaseLogs.get(PipelinePhase.all(currentPhase).id).foreach(
          _.appendText("Stage restored from the previous session manifest.\n")
        )
      }
    }
  }

  private lazy val datasetPane: BorderPane = new BorderPane {
    top = new VBox {
      spacing = 12
      children = Seq(
        new Label("Explore the dataset") {
          font = Font.font("System", FontWeight.Bold, 24.0)
        },
        new Label("Select a category and colour, then inspect a sample of the available resources."),
        new FlowPane {
          hgap = 14
          vgap = 8
          alignment = Pos.CenterLeft
          children = Seq(
            labelledControl("Article type", articleTypeCombo),
            labelledControl("Colour", colourCombo),
            labelledControl("Sample size", sampleSizeSpinner),
            new Button("New sample") {
              onAction = _ => refreshSamples()
            },
            loadingIndicator,
            statusLabel
          )
        },
        operationControls(PipelinePhase.Dataset)
      )
    }
    center = new SplitPane {
      dividerPositions = 0.57
      minWidth = 980
      prefHeight = 360
      items ++= Seq(
        new ScrollPane {
          fitToWidth = true
          content = sampleGrid
        }.delegate,
        summaryTable.delegate
      )
    }
    bottom = new VBox {
      spacing = 8
      padding = Insets(10, 0, 0, 0)
      children = Seq(
        new FlowPane {
          hgap = 22
          vgap = 6
          children = Seq(totalLabel, warningCountLabel)
        },
        resultsAndWarnings(PipelinePhase.Dataset)
      )
    }
  }

  private lazy val operationPanes: Map[Int, VBox] = PipelinePhase.all.zipWithIndex.drop(1).map {
    case (phase, index) => index -> buildOperationPane(phase)
  }.toMap

  /** Builds the operation pane for a specific pipeline phase, including the description, configuration controls, and results/warnings.
   * This method is called when constructing the UI for each phase of the pipeline.
   *
   * @param phase The pipeline phase for which to build the operation pane.
   * @return A VBox containing the operation pane for the specified phase.
   */
  private def buildOperationPane(phase: PipelinePhase): VBox = {
    val description = phase match {
      case PipelinePhase.Preprocessing => "Resize and centre the images, validate them and create the checkpoint."
      case PipelinePhase.Augmentation => "Balance the classes by generating new images and save the augmented metadata."
      case PipelinePhase.Split => "Create separate training, validation and test sets with images and metadata."
      case PipelinePhase.Training => "Train the BigDL classifier with the selected parameters and save the model."
      case PipelinePhase.Evaluation => "Load the saved model and calculate accuracy on the test set."
      case _ => "Prepare the resources required by the pipeline."
    }

    val configuration: Seq[scalafx.scene.Node] = phase match {
      case PipelinePhase.Training => Seq(
        labelledControl("Epochs", epochsSpinner),
        labelledControl(s"Batch size (multiples of ${ParallelismSettings.localWorkerThreads})", batchSizeCombo),
        labelledControl("Optimizer", optimizerCombo),
        labelledControl("Learning rate", learningRateField)
      )
      case PipelinePhase.Evaluation => Seq(
        labelledControl(s"Test batch (multiples of ${ParallelismSettings.localWorkerThreads})", evaluationBatchSizeCombo)
      )
      case _ => Seq.empty
    }

    val controls = operationControls(phase)
    val title = new Label(phase.label) { font = Font.font("System", FontWeight.Bold, 28.0) }
    val descriptionLabel = new Label(description) { wrapText = true }
    val configurationPane = new FlowPane {
      hgap = 14
      vgap = 8
      alignment = Pos.CenterLeft
      children = configuration
    }

    if (phase == PipelinePhase.Evaluation) {
      val matrixPane = new VBox {
        spacing = 6
        padding = Insets(6)
        minWidth = 300
        children = Seq(
          new Label("Confusion matrix") {
            font = Font.font("System", FontWeight.Bold, 18.0)
          },
          new Label("Rows: actual class · Columns: predicted class") {
            wrapText = true
          },
          new HBox {
            spacing = 8
            alignment = Pos.TopCenter
            VBox.setVgrow(this, Priority.Always)
            children = Seq(
              new ScrollPane {
                fitToWidth = true
                fitToHeight = true
                pannable = true
                minHeight = 160
                prefHeight = 310
                content = confusionMatrixGrid
                HBox.setHgrow(this, Priority.Always)
              },
              confusionColourScale
            )
          },
          confusionMatrixLegend
        )
      }
      new VBox {
        spacing = 10
        children = Seq(
          new HBox {
            spacing = 20
            alignment = Pos.CenterLeft
            children = Seq(
              new VBox {
                spacing = 4
                children = Seq(title, descriptionLabel)
              },
              configurationPane
            )
          },
          new SplitPane {
            dividerPositions = 0.38
            VBox.setVgrow(this, Priority.Always)
            items ++= Seq(phaseResultView(phase).delegate, matrixPane.delegate)
          },
          new SplitPane {
            dividerPositions = 0.58
            items ++= Seq(controls.delegate, warningPanel(compact = true).delegate)
          }
        )
      }
    } else {
      new VBox {
        spacing = 16
        children = Seq(title, descriptionLabel, configurationPane, controls, resultsAndWarnings(phase))
      }
    }
  }

  /** Creates a SplitPane containing the results and warnings for a specific pipeline phase.
   * The left pane displays the results, while the right pane shows any warnings or errors.
   *
   * @param phase The pipeline phase for which to display results and warnings.
   * @return A SplitPane containing the results and warnings for the specified phase.
   */
  private def resultsAndWarnings(phase: PipelinePhase): SplitPane = {
    val compact = phase == PipelinePhase.Dataset
    new SplitPane {
      dividerPositions = 0.58
      minWidth = 940
      prefHeight = if (compact) 165 else 285
      maxHeight = if (compact) 185 else Double.MaxValue
      items ++= Seq(
        phaseResultView(phase).delegate,
        warningPanel(compact).delegate
      )
    }
  }

  /** Creates a TitledPane containing a TableView of warnings and errors for the dataset.
   * The table displays the level, stage, category, resource, and message for each warning or error.
   * The style of each row is determined by the level of the warning (Error or Warning).
   *
   * @param compact If true, the pane is displayed in a compact mode with reduced height.
   * @return A TitledPane containing the warnings and errors table.
   */
  private def warningPanel(compact: Boolean): TitledPane = {
    val table = new TableView[DatasetWarning](warningItems) {
      prefHeight = if (compact) 135 else 260
      placeholder = new Label("No warnings detected")
      columns ++= Seq(
        new TableColumn[DatasetWarning, String] {
          text = "Level"
          prefWidth = 75
          cellValueFactory = value => StringProperty(value.value.level)
        }.delegate,
        new TableColumn[DatasetWarning, String] {
          text = "Stage"
          prefWidth = 100
          cellValueFactory = value => StringProperty(value.value.phase)
        }.delegate,
        new TableColumn[DatasetWarning, String] {
          text = "Category"
          prefWidth = 125
          cellValueFactory = value => StringProperty(value.value.category)
        }.delegate,
        new TableColumn[DatasetWarning, String] {
          text = "Resource"
          prefWidth = 140
          cellValueFactory = value => StringProperty(value.value.resource)
        }.delegate,
        new TableColumn[DatasetWarning, String] {
          text = "Message"
          prefWidth = 300
          cellValueFactory = value => StringProperty(value.value.message)
        }.delegate
      )
    }
    table.delegate.setRowFactory(
      new javafx.util.Callback[
        javafx.scene.control.TableView[DatasetWarning],
        javafx.scene.control.TableRow[DatasetWarning]
      ] {
        override def call(
            ignored: javafx.scene.control.TableView[DatasetWarning]
        ): javafx.scene.control.TableRow[DatasetWarning] =
          new javafx.scene.control.TableRow[DatasetWarning] {
            override def updateItem(item: DatasetWarning, empty: Boolean): Unit = {
              super.updateItem(item, empty)
              getStyleClass.removeAll("issue-warning", "issue-error")
              if (!empty && item != null) {
                getStyleClass.add(if (item.level == "Error") "issue-error" else "issue-warning")
              }
            }
          }
      }
    )
    val pane = new TitledPane {
      text = s"Warnings and errors (${warningItems.size})"
      expanded = true
      collapsible = false
      content = table
    }
    warningPanels += pane
    pane
  }

  /** Creates a VBox containing the results view for a specific pipeline phase.
   * The content of the results view varies depending on the phase, displaying relevant information such as per-class results,
   * training loss and accuracy charts, split results, or sample images.
   *
   * @param phase The pipeline phase for which to display the results view.
   * @return A VBox containing the results view for the specified phase.
   */
  private def phaseResultView(phase: PipelinePhase): scalafx.scene.Node = {
    if (phase == PipelinePhase.Evaluation) {
      new VBox {
        spacing = 6
        padding = Insets(6)
        minWidth = 245
        VBox.setVgrow(classAccuracyTable, Priority.Always)
        children = Seq(
          new Label("Per-class results") { font = Font.font("System", FontWeight.Bold, 18.0) },
          classAccuracyTable
        )
      }
    } else if (phase == PipelinePhase.Training) {
      new VBox {
        spacing = 6
        children = Seq(trainingLossChart, trainingAccuracyChart)
      }
    } else if (phase == PipelinePhase.Split) {
      new VBox {
        spacing = 8
        children = Seq(
          new Label("Split result") { font = Font.font("System", FontWeight.Bold, 17.0) },
          new Label("Training, validation and test counts will be shown in the log when complete.") {
            wrapText = true
          }
        )
      }
    } else {
      val grid = new TilePane {
        hgap = 10
        vgap = 10
        padding = Insets(8)
        prefColumns = 6
      }
      phaseResultGrids(phase.id) = grid
      new VBox {
        spacing = 7
        children = Seq(
          new Label("Result sample") { font = Font.font("System", FontWeight.Bold, 17.0) },
          new ScrollPane {
            fitToWidth = true
            prefHeight = if (phase == PipelinePhase.Dataset) 130 else 245
            content = grid
          }
        )
      }
    }
  }

  /** Creates a VBox containing the operation controls for a specific pipeline phase, including the status label, timer, progress bar, log area, and run/cancel buttons.
   * The controls are dynamically updated based on the phase and the current state of the pipeline.
   *
   * @param phase The pipeline phase for which to create the operation controls.
   * @return A VBox containing the operation controls for the specified phase.
   */
  private def operationControls(phase: PipelinePhase): VBox = {
    val status = new Label("Ready") { style = "-fx-font-weight: bold;" }
    val timer = new Label("Time: 00:00:00")
    val progress = new ProgressBar {
      progress = 0.0
      minWidth = 220
      maxWidth = Double.MaxValue
    }
    val progressChunk = new Region {
      minWidth = 72
      prefWidth = 72
      maxWidth = 72
      minHeight = 8
      prefHeight = 8
      maxHeight = 8
      visible = false
      styleClass.add("bouncing-progress-chunk")
    }
    val progressContainer = new StackPane {
      minWidth = 220
      maxWidth = Double.MaxValue
      prefHeight = 12
      alignment = Pos.CenterLeft
      children = Seq(progress, progressChunk)
    }
    val log = new TextArea {
      editable = false
      wrapText = true
      prefRowCount = phase match {
        case PipelinePhase.Dataset | PipelinePhase.Evaluation => 3
        case _ => 12
      }
      promptText = "Stage status and messages will appear here."
    }
    val run = new Button(if (phase == PipelinePhase.Dataset) "Prepare dataset" else s"Start ${phase.label}") {
      style = "-fx-background-color: #3f78bd; -fx-text-fill: #f2f6fa; -fx-font-weight: bold;"
      onAction = _ => startPipelinePhase(phase)
    }
    val cancel = new Button("Cancel") {
      disable = true
      onAction = _ => pipelineController.cancel()
    }

    phaseStatuses(phase.id) = status
    phaseTimers(phase.id) = timer
    phaseProgress(phase.id) = progress
    val progressAnimation = new JfxTranslateTransition(Duration.millis(1400), progressChunk.delegate)
    progressAnimation.setCycleCount(JfxAnimation.INDEFINITE)
    progressAnimation.setAutoReverse(true)
    progressAnimation.setInterpolator(JfxInterpolator.EASE_BOTH)
    phaseProgressAnimations(phase.id) = progressAnimation
    phaseProgressContainers(phase.id) = progressContainer
    phaseProgressChunks(phase.id) = progressChunk
    phaseLogs(phase.id) = log
    phaseRunButtons(phase.id) = run
    phaseCancelButtons(phase.id) = cancel

    new VBox {
      spacing = 9
      padding = Insets(12)
      style = "-fx-background-color: #202936; -fx-border-color: #3b485a; -fx-background-radius: 6; -fx-border-radius: 6;"
      children = Seq(
        new HBox {
          spacing = 12
          alignment = Pos.CenterLeft
          children = Seq(run, cancel, status, timer)
        },
        progressContainer,
        log
      )
    }
  }

  /** Starts the specified pipeline phase by validating the configuration and invoking the pipeline controller.
   * If the configuration is invalid or another phase is already running, a warning message is displayed.
   *
   * @param phase The pipeline phase to start.
   */
  private def startPipelinePhase(phase: PipelinePhase): Unit = {
    val learningRate = Try(learningRateField.text.value.trim.toDouble).toOption
    if (phase == PipelinePhase.Training && (learningRate.isEmpty || learningRate.exists(_ <= 0.0))) {
      showPipelineWarning(phase, "The learning rate must be greater than zero.")
      return
    }
    val selectedBatchSize = if (phase == PipelinePhase.Evaluation) {
      evaluationBatchSizeCombo.value.value
    } else {
      batchSizeCombo.value.value
    }
    Try {
      PipelineConfigBuilder()
        .withBatchSize(selectedBatchSize)
        .withEpochs(epochsSpinner.value.value)
        .withOptimizer(optimizerCombo.value.value)
        .withLearningRate(learningRate.getOrElse(0.001))
        .build()
    } match {
      case Success(config) =>
        if (!pipelineController.start(phase, config)) {
          showPipelineWarning(phase, "Another pipeline stage is already running.")
        }
      case Failure(exception) =>
        showPipelineWarning(
          phase,
          Option(exception.getMessage).getOrElse("Invalid configuration"),
          category = "Configuration"
        )
    }
  }

  /** Handles pipeline events emitted by the PipelineController and updates the UI accordingly.
   * This method is called whenever a pipeline event occurs, such as starting, completing, or failing a phase.
   *
   * @param event The pipeline event to handle.
   */
  private def handlePipelineEvent(event: PipelineEvent): Unit = Platform.runLater {
    val status = phaseStatuses.get(event.phase.id)
    val timer = phaseTimers.get(event.phase.id)
    val progress = phaseProgress.get(event.phase.id)
    val log = phaseLogs.get(event.phase.id)

    event match {
      case PipelineStarted(_) =>
        val phaseIndex = PipelinePhase.all.indexOf(event.phase)
        completedPhases.retain(_ < phaseIndex)
        recoveredPhases.retain(_ < phaseIndex)
        refreshNavigationButtons()
        phaseRunButtons.values.foreach(_.disable = true)
        phaseCancelButtons.get(event.phase.id).foreach(_.disable = false)
        setConfigurationDisabled(event.phase, disabled = true)
        if (event.phase == PipelinePhase.Evaluation) {
          classAccuracyItems.clear()
          showEmptyConfusionMatrix()
        }
        if (event.phase == PipelinePhase.Training) {
          clearTrainingMetrics()
        }
        status.foreach(_.text = "Running")
        log.foreach(clearLogSeverity)
        progress.foreach(_.progress = 0.0)
        startProgressBounce(event.phase)
        log.foreach(_.appendText(s"Starting ${event.phase.label}...\n"))
      case PipelineMessage(_, message, warning) =>
        if (warning) {
          showPipelineWarning(event.phase, message, category = warningCategory(message))
        } else {
          log.foreach(_.appendText(message + "\n"))
        }
      case PipelineElapsed(_, seconds) => timer.foreach(_.text = s"Time: ${formatDuration(seconds)}")
      case PipelineTrainingProgress(_, epoch, totalEpochs, batch, totalBatches, appendToLog) =>
        stopProgressBounce(event.phase)
        status.foreach(_.text = s"Epoch $epoch/$totalEpochs · Batch $batch/$totalBatches")
        val completedBeforeCurrent = (epoch - 1).toLong * totalBatches + batch
        val total = totalEpochs.toLong * totalBatches
        progress.foreach(_.progress = completedBeforeCurrent.toDouble / total.toDouble)
        if (appendToLog) {
          log.foreach(_.appendText(s"Epoch $epoch/$totalEpochs · Batch $batch/$totalBatches\n"))
        }
      case PipelineTrainingMetric(_, TrainingMetric.Loss, epoch, value) =>
        trainingLossSeries.getData.add(
          new XYChart.Data[String, Number](epoch.toString, java.lang.Double.valueOf(value))
        )
      case PipelineTrainingMetric(_, TrainingMetric.ValidationAccuracy, epoch, value) =>
        trainingAccuracySeries.getData.add(
          new XYChart.Data[String, Number](epoch.toString, java.lang.Double.valueOf(value * 100.0))
        )
      case PipelineClassAccuracies(_, _, values) =>
        classAccuracyItems.clear()
        classAccuracyItems ++= values
      case PipelineConfusionMatrix(_, classNames, values) =>
        renderConfusionMatrix(classNames, values)
      case PipelineCompleted(_, seconds, result) =>
        finishPhaseControls(event.phase, "Completed", seconds, success = true)
        completedPhases += PipelinePhase.all.indexOf(event.phase)
        refreshNavigationButtons()
        refreshPhaseImages(event.phase)
        log.foreach(_.appendText(result + "\n"))
      case PipelineCancelled(_, seconds) =>
        finishPhaseControls(event.phase, "Cancelled", seconds, success = false)
        completedPhases -= PipelinePhase.all.indexOf(event.phase)
        refreshNavigationButtons()
        log.foreach(_.appendText("Stage cancelled. Run it again before continuing to regenerate all outputs.\n"))
      case PipelineFailed(_, seconds, cause) =>
        finishPhaseControls(event.phase, "Error", seconds, success = false)
        completedPhases -= PipelinePhase.all.indexOf(event.phase)
        refreshNavigationButtons()
        val message = Option(cause.getMessage).getOrElse(cause.getClass.getSimpleName)
        log.foreach(_.appendText(s"ERROR: $message\n"))
        log.foreach(markLogError)
        showPipelineError(event.phase, message)
    }
  }

  /** Clears the training loss and accuracy metrics from the charts.
   * This method is called when starting a new training phase to reset the displayed metrics.
   */
  private def clearTrainingMetrics(): Unit = {
    trainingLossSeries.getData.clear()
    trainingAccuracySeries.getData.clear()
  }

  /** Refreshes the state of the navigation buttons (Back and Next) based on the current phase and completed phases.
   * The Back button is disabled when on the first phase, and the Next button is disabled when on the last phase or if the current phase is not completed.
   */
  private def refreshNavigationButtons(): Unit = {
    backButton.disable = currentPhase == 0
    nextButton.disable = currentPhase == phases.size - 1 || !completedPhases.contains(currentPhase)
  }

  /** Refreshes the sample images displayed for a specific pipeline phase.
   * Depending on the phase, it retrieves the appropriate folder containing the images and updates the UI with image cards.
   * If no images are found, a message is displayed indicating that there are no images to display.
   *
   * @param phase The pipeline phase for which to refresh the sample images.
   */
  private def refreshPhaseImages(phase: PipelinePhase): Unit = {
    val folder = phase match {
      case PipelinePhase.Dataset => Some(DatasetPaths.FILTERED_IMG_FOLDER)
      case PipelinePhase.Preprocessing => Some(DatasetPaths.SQUARED_IMG_FOLDER)
      case PipelinePhase.Augmentation => Some(DatasetPaths.CONSOLIDATED_AUGMENTED_IMG_FOLDER)
      case _ => None
    }
    for {
      folderPath <- folder
      grid <- phaseResultGrids.get(phase.id)
    } {
      grid.children.clear()
      val rootPath = Paths.get(folderPath)
      if (Files.isDirectory(rootPath)) {
        val stream = Files.walk(rootPath)
        val files = try {
          import scala.collection.JavaConverters._
          stream.iterator().asScala
            .filter(path => Files.isRegularFile(path))
            .filter(path => {
              val name = path.getFileName.toString.toLowerCase
              name.endsWith(".jpg") || name.endsWith(".png")
            })
            .take(18)
            .map(_.toFile)
            .toVector
        } finally stream.close()
        files.foreach(file => grid.children.add(fileImageCard(file)))
      }
      if (grid.children.isEmpty) grid.children.add(new Label("No images to display."))
    }
  }

  /** Creates a VBox containing an image card for a specific file.
   * The card displays the image and its filename, and is styled with a background color and border.
   *
   * @param file The file for which to create the image card.
   * @return A VBox containing the image card for the specified file.
   */
  private def fileImageCard(file: File): VBox = {
    val card = new VBox {
      alignment = Pos.Center
      spacing = 4
      padding = Insets(6)
      prefWidth = 125
      style = "-fx-background-color: #222b38; -fx-border-color: #3b485a; -fx-border-radius: 5; -fx-background-radius: 5;"
      children = Seq(
        new ImageView {
          image = new Image(file.toURI.toString, 105, 105, preserveRatio = true, smooth = true, backgroundLoading = true)
          fitWidth = 105
          fitHeight = 105
          preserveRatio = true
        },
        new Label(file.getName) { maxWidth = 115 }
      )
    }
    card
  }

  /** Updates the UI controls after a pipeline phase has finished, enabling/disabling buttons, updating status text, timer, and progress bar.
   *
   * @param phase The pipeline phase that has finished.
   * @param text The status text to display (e.g., "Completed", "Cancelled", "Error").
   * @param seconds The elapsed time in seconds for the phase.
   * @param success A boolean indicating whether the phase completed successfully.
   */
  private def finishPhaseControls(phase: PipelinePhase, text: String, seconds: Long, success: Boolean): Unit = {
    stopProgressBounce(phase)
    phaseRunButtons.values.foreach(_.disable = false)
    phaseCancelButtons.values.foreach(_.disable = true)
    setConfigurationDisabled(phase, disabled = false)
    phaseStatuses.get(phase.id).foreach(_.text = text)
    phaseTimers.get(phase.id).foreach(_.text = s"Time: ${formatDuration(seconds)}")
    phaseProgress.get(phase.id).foreach(_.progress = if (success) 1.0 else 0.0)
  }

  /** Starts the bouncing animation for the progress bar chunk for a specific pipeline phase.
   * The animation moves the chunk back and forth within the progress bar container to indicate that the phase is in progress.
   *
   * @param phase The pipeline phase for which to start the progress bounce animation.
   */
  private def startProgressBounce(phase: PipelinePhase): Unit = {
    for {
      animation <- phaseProgressAnimations.get(phase.id)
      container <- phaseProgressContainers.get(phase.id)
      chunk <- phaseProgressChunks.get(phase.id)
    } {
      animation.stop()
      chunk.translateX = 0.0
      chunk.visible = true
      val travel = math.max(0.0, container.width.value - chunk.prefWidth.value)
      animation.setFromX(0.0)
      animation.setToX(travel)
      animation.playFromStart()
    }
  }

  /** Stops the bouncing animation for the progress bar chunk for a specific pipeline phase.
   * The chunk is hidden and its position is reset to the starting point.
   *
   * @param phase The pipeline phase for which to stop the progress bounce animation.
   */
  private def stopProgressBounce(phase: PipelinePhase): Unit = {
    phaseProgressAnimations.get(phase.id).foreach(_.stop())
    phaseProgressChunks.get(phase.id).foreach { chunk =>
      chunk.visible = false
      chunk.translateX = 0.0
    }
  }

  /** Clears the error styling from the log TextArea, removing any "log-error" style class that may have been applied.
   *
   * @param log The TextArea representing the log for which to clear the error styling.
   */
  private def clearLogSeverity(log: TextArea): Unit = {
    log.styleClass.remove("log-error")
  }

  /** Applies error styling to the log TextArea, adding a "log-error" style class if it is not already present.
   *
   * @param log The TextArea representing the log for which to apply the error styling.
   */
  private def markLogError(log: TextArea): Unit = {
    if (!log.styleClass.contains("log-error")) log.styleClass.add("log-error")
  }

  /** Enables or disables the configuration controls for a specific pipeline phase based on the provided boolean value.
   * This method is used to prevent user interaction with configuration controls while a phase is running.
   *
   * @param phase The pipeline phase for which to enable or disable the configuration controls.
   * @param disabled A boolean indicating whether to disable (true) or enable (false) the controls.
   */
  private def setConfigurationDisabled(phase: PipelinePhase, disabled: Boolean): Unit = phase match {
    case PipelinePhase.Training =>
      epochsSpinner.disable = disabled
      batchSizeCombo.disable = disabled
      optimizerCombo.disable = disabled
      learningRateField.disable = disabled
    case PipelinePhase.Evaluation =>
      evaluationBatchSizeCombo.disable = disabled
    case _ =>
  }

  /** Displays a placeholder message in the confusion matrix grid and legend, indicating that evaluation is in progress.
   * This method is called when the evaluation phase starts, before the actual confusion matrix data is available.
   */
  private def showEmptyConfusionMatrix(): Unit = {
    confusionMatrixGrid.children.clear()
    confusionMatrixGrid.children.add(new Label("Evaluation in progress..."))
    confusionMatrixLegend.children.clear()
    confusionScaleMaximum.text = "0"
    confusionScaleMiddle.text = "0"
  }

  /** Renders the confusion matrix in the UI based on the provided class names and values.
   * The confusion matrix is displayed in a grid format, with color intensity representing the counts of predictions.
   *
   * @param classNames A vector of class names corresponding to the rows and columns of the confusion matrix.
   * @param values A vector of vectors containing the counts for each actual vs. predicted class combination.
   */
  private def renderConfusionMatrix(classNames: Vector[String], values: Vector[Vector[Int]]): Unit = {
    confusionMatrixGrid.children.clear()
    confusionMatrixLegend.children.clear()
    val maximum = values.flatten.foldLeft(0)(math.max)
    confusionScaleMaximum.text = maximum.toString
    confusionScaleMiddle.text = (maximum / 2).toString

    /** Creates a Label for the axis of the confusion matrix with specific styling.
     *
     * @param text The text to display in the label.
     * @return A Label with the specified text and styling for the confusion matrix axis.
     */
    def axisLabel(text: String): Label = new Label(text) {
      minWidth = 36
      prefWidth = 40
      minHeight = 20
      maxWidth = Double.MaxValue
      maxHeight = Double.MaxValue
      alignment = Pos.Center
      style = "-fx-font-weight: bold; -fx-font-size: 11px;"
    }

    confusionMatrixGrid.add(axisLabel("R \\ P"), 0, 0)
    classNames.zipWithIndex.foreach { case (name, index) =>
      val number = (index + 1).toString
      confusionMatrixGrid.add(axisLabel(number), index + 1, 0)
      confusionMatrixGrid.add(axisLabel(number), 0, index + 1)
      confusionMatrixLegend.children.add(new Label(s"$number = $name") {
        minWidth = 105
        style = "-fx-font-size: 11px; -fx-padding: 2 5 2 5;"
      }.delegate)
    }

    values.zipWithIndex.foreach { case (row, actualIndex) =>
      row.zipWithIndex.foreach { case (count, predictedIndex) =>
        val intensity = if (maximum == 0) 0.0 else count.toDouble / maximum.toDouble
        val red = 25 + (intensity * 220).toInt
        val green = 85 + (intensity * 135).toInt
        val blue = 55 - (intensity * 5).toInt
        val textColour = if (intensity >= 0.55) "#171b22" else "white"
        val cell = new Label(count.toString) {
          minWidth = 36
          prefWidth = 40
          maxWidth = Double.MaxValue
          minHeight = 20
          prefHeight = 28
          maxHeight = Double.MaxValue
          alignment = Pos.Center
          GridPane.setHgrow(this, Priority.Always)
          GridPane.setVgrow(this, Priority.Always)
          style =
            s"-fx-background-color: rgb($red, $green, $blue); " +
              s"-fx-text-fill: $textColour; -fx-border-color: #665c32; -fx-font-size: 10px; -fx-padding: 1 3;"
        }
        confusionMatrixGrid.add(cell, predictedIndex + 1, actualIndex + 1)
      }
    }
  }

  /** Displays a warning message in the pipeline UI for a specific phase, with an optional category and resource.
   * The warning is added to the list of warnings and errors, and the warning count label is updated.
   *
   * @param phase The pipeline phase for which the warning is displayed.
   * @param message The warning message to display.
   * @param category An optional category for the warning (default is "Processing").
   * @param resource An optional resource associated with the warning (default is "-").
   */
  private def showPipelineWarning(phase: PipelinePhase, message: String, category: String = "Processing", resource: String = "-"): Unit = {
    addPipelineIssue("Warning", phase, category, resource, message)
  }

  /** Displays an error message in the pipeline UI for a specific phase.
   * The error is added to the list of warnings and errors, and the warning count label is updated.
   *
   * @param phase The pipeline phase for which the error is displayed.
   * @param message The error message to display.
   */
  private def showPipelineError(phase: PipelinePhase, message: String): Unit = {
    addPipelineIssue("Error", phase, "Execution", phase.label, message)
  }

  /** Adds a warning or error to the list of pipeline issues, updates the warning count label, and refreshes the warning panel titles.
   *
   * @param level The severity level of the issue (e.g., "Warning" or "Error").
   * @param phase The pipeline phase associated with the issue.
   * @param category The category of the issue (e.g., "Configuration", "Processing").
   * @param resource The resource associated with the issue (e.g., file name, phase label).
   * @param message The message describing the issue.
   */
  private def addPipelineIssue(level: String, phase: PipelinePhase, category: String, resource: String, message: String
  ): Unit = {
    warningItems += DatasetWarning(level, phase.label, category, resource, message)
    warningCountLabel.text = s"Issues: ${warningItems.size}"
    refreshWarningPanelTitles()
  }

  /** Determines the category of a warning based on its message content.
   * The method normalizes the message to lowercase and checks for specific keywords to classify the warning.
   *
   * @param message The warning message to categorize.
   * @return A string representing the category of the warning (e.g., "Invalid images", "Configuration", "Cancellation", "Processing").
   */
  private def warningCategory(message: String): String = {
    val normalized = message.toLowerCase
    if (normalized.contains("image") || normalized.contains("tensor")) "Invalid images"
    else if (normalized.contains("learning rate") || normalized.contains("batch")) "Configuration"
    else if (normalized.contains("interrupt") || normalized.contains("cancel")) "Cancellation"
    else "Processing"
  }

  /** Refreshes the titles of all warning panels to reflect the current count of warnings and errors.
   * This method is called whenever a new warning or error is added to ensure that the UI displays the correct count.
   */
  private def refreshWarningPanelTitles(): Unit =
    warningPanels.foreach(_.text = s"Warnings and errors (${warningItems.size})")

  /** Formats a duration in seconds into a string representation in the format "HH:MM:SS".
   *
   * @param seconds The duration in seconds to format.
   * @return A string representing the formatted duration in "HH:MM:SS" format.
   */
  private def formatDuration(seconds: Long): String = {
    val hours = seconds / 3600
    val minutes = (seconds % 3600) / 60
    val remainingSeconds = seconds % 60
    f"$hours%02d:$minutes%02d:$remainingSeconds%02d"
  }

  /** Shuts down the pipeline controller, releasing any resources and stopping any ongoing processes.
   * This method is called when the application is closing or when the user requests to terminate the pipeline.
   */
  def shutdown(): Unit = pipelineController.shutdown()

  /** Creates a VBox containing a label and a control (e.g., spinner, combo box) for use in the configuration pane.
   * The label is displayed above the control, and the spacing between them is set to 4 pixels.
   *
   * @param labelText The text to display in the label.
   * @param control The control to display below the label.
   * @return A VBox containing the label and control with specified spacing.
   */
  private def labelledControl(labelText: String, control: scalafx.scene.Node): VBox = new VBox {
    spacing = 4
    children = Seq(
      new Label(labelText) { style = "-fx-font-weight: bold;" },
      control
    )
  }

  /** Retrieves the currently selected article type from the article type combo box.
   * If the selected value is "All", it returns None to indicate that no specific article type is selected.
   *
   * @return An Option containing the selected article type, or None if "All" is selected.
   */
  private def selectedArticleType: Option[String] = Option(articleTypeCombo.value.value).filter(_ != All)
  
  /** Retrieves the currently selected colour from the colour combo box.
   * If the selected value is "All", it returns None to indicate that no specific colour is selected.
   *
   * @return An Option containing the selected colour, or None if "All" is selected.
   */
  private def selectedColour: Option[String] = Option(colourCombo.value.value).filter(_ != All)

  private def refreshDatasetView(): Unit = {
    snapshot.foreach { data =>
      summaryItems.clear()
      summaryItems ++= data.summaries(selectedArticleType, selectedColour)
      val selectedCount = data.filtered(selectedArticleType, selectedColour).size
      totalLabel.text = s"Images in selection: $selectedCount"
      refreshSamples()
    }
  }

  private def refreshSamples(): Unit = {
    snapshot.foreach { data =>
      val selected = data.sample(selectedArticleType, selectedColour, sampleSizeSpinner.value.value)
      sampleGrid.children.clear()
      selected.foreach(item => sampleGrid.children.add(imageCard(item)))
      if (selected.isEmpty) {
        sampleGrid.children.add(new Label("No images match the selected filters."))
      }
    }
  }

  private def imageCard(item: DatasetItem): VBox = {
    val preview = new ImageView {
      image = new Image(item.imageFile.toURI.toString, 145, 145, preserveRatio = true, smooth = true, backgroundLoading = true)
      fitWidth = 145
      fitHeight = 145
      preserveRatio = true
    }

    val card = new VBox {
      alignment = Pos.Center
      spacing = 5
      padding = Insets(8)
      prefWidth = 170
      style = "-fx-background-color: #222b38; -fx-border-color: #3b485a; -fx-background-radius: 6; -fx-border-radius: 6;"
      children = Seq(
        preview,
        new Label(item.articleType) { style = "-fx-font-weight: bold;" },
        new Label(s"${item.baseColour} · ID ${item.id}")
      )
    }

    card
  }
}
