import java.io.File
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.time.Instant

import scala.collection.JavaConverters._

/** Persists pipeline progress and validates completed phases before restoring them. */
object PipelineStateStore {
  private val stateFile = new File(DatasetPaths.FINAL_CSV_OUTPUT_FOLDER, "pipeline-state.json")
  private val phasesPattern = """"completedPhases"\s*:\s*\[([^\]]*)\]""".r
  private val quotedValuePattern = """"([^\"]+)""".r

  /**
   * Restores completed phases in order while their artifacts exist and no incomplete marker is present.
   * @return The consecutive prefix of phases that can be restored.
   */
  def loadValidated(): Vector[PipelinePhase] = synchronized {
    val recordedIds = readRecordedIds()
    PipelinePhase.all.takeWhile { phase =>
      recordedIds.contains(phase.id) && !markIncompleted(phase).isFile && artifactsExist(phase)
    }
  }

  /**
   * Clears recorded completion for the phase being started and all subsequent phases.
   * @param phase The phase being started.
   */
  def markStarted(phase: PipelinePhase): Unit = synchronized {
    val phaseIndex = PipelinePhase.all.indexOf(phase)
    val retained = readRecordedIds().filter { id =>
      PipelinePhase.all.indexWhere(_.id == id) < phaseIndex
    }
    write(retained)
  }

  /**
   * Records completion while retaining only consecutive completed phases.
   * @param phase The phase that finished successfully.
   */
  def markCompleted(phase: PipelinePhase): Unit = synchronized {
    val completedIds = readRecordedIds() + phase.id
    val sequential = PipelinePhase.all.takeWhile(p => completedIds.contains(p.id)).map(_.id).toSet
    write(sequential)
  }

  /**
   * Reads the completed phase IDs from the state file.
   * @return The recorded IDs, or an empty set if the file or completed phase list is absent.
   */
  private def readRecordedIds(): Set[String] = {
    if (!stateFile.isFile) return Set.empty
    val json = new String(Files.readAllBytes(stateFile.toPath), StandardCharsets.UTF_8)
    phasesPattern.findFirstMatchIn(json).map { matched =>
      quotedValuePattern.findAllMatchIn(matched.group(1)).map(_.group(1)).toSet
    }.getOrElse(Set.empty)
  }

  /**
   * Writes the ordered completion state to a temporary file before replacing the state file.
   * @param completedIds The phase IDs to persist.
   */
  private def write(completedIds: Set[String]): Unit = {
    Option(stateFile.getParentFile).foreach(_.mkdirs())
    val ordered = PipelinePhase.all.map(_.id).filter(completedIds.contains)
    val lastCompleted = ordered.lastOption.map(id => "\"" + id + "\"").getOrElse("null")
    val phaseValues = ordered.map(id => "\"" + id + "\"").mkString(", ")
    val json =
      s"""{
         |  "schemaVersion": 1,
         |  "completedPhases": [$phaseValues],
         |  "lastCompletedPhase": $lastCompleted,
         |  "updatedAt": "${Instant.now()}"
         |}
         |""".stripMargin

    val temporary = stateFile.toPath.resolveSibling(stateFile.getName + ".tmp")
    Files.write(temporary, json.getBytes(StandardCharsets.UTF_8))
    DataExceptions.moveWithAtomicFallback(temporary, stateFile.toPath)
  }

  /**
   * Resolves the marker used to identify an incomplete phase.
   * @param phase The phase associated with the marker.
   * @return The marker file path.
   */
  private def markIncompleted(phase: PipelinePhase): File =
    new File(DatasetPaths.FINAL_CSV_OUTPUT_FOLDER, s".${phase.id}.incomplete")

  /**
   * Checks whether a phase has the saved artifacts needed to restore its completion state.
   * @param phase The phase to check.
   * @return True if the required artifacts are available.
   */
  private def artifactsExist(phase: PipelinePhase): Boolean = phase match {
    case PipelinePhase.Dataset => containsImage(new File(DatasetPaths.FILTERED_IMG_FOLDER))
    case PipelinePhase.Preprocessing =>
      new File(DatasetPaths.FINAL_CSV_OUTPUT_FOLDER, "checkpoint.csv").isFile &&
        containsImage(new File(DatasetPaths.SQUARED_IMG_FOLDER))
    case PipelinePhase.Augmentation =>
      new File(DatasetPaths.FINAL_CSV_OUTPUT_FOLDER, "augmented_dataset_metadata.csv").isFile &&
        containsImage(new File(DatasetPaths.CONSOLIDATED_AUGMENTED_IMG_FOLDER))
    case PipelinePhase.Split =>
      Seq("train", "validation", "test").forall { name =>
        new File(DatasetPaths.FINAL_CSV_OUTPUT_FOLDER, s"${name}_dataset_metadata.csv").isFile &&
          containsImage(new File(DatasetPaths.datasetSplitPath(name)))
      }
    case PipelinePhase.Training =>
      new File(DatasetPaths.MODELS_DIR, "image_classifier.bigdl").isFile
    case PipelinePhase.Evaluation => false
  }

  /**
   * Searches the directory tree for a JPEG or PNG file.
   * @param folder The directory to search.
   * @return True if at least one image file is found.
   */
  private def containsImage(folder: File): Boolean = {
    if (!folder.isDirectory) return false
    val stream = Files.walk(folder.toPath)
    try {
      stream.iterator().asScala.exists { path =>
        if (!Files.isRegularFile(path)) false
        else {
          val name = path.getFileName.toString.toLowerCase
          name.endsWith(".jpg") || name.endsWith(".png")
        }
      }
    } finally stream.close()
  }
}
