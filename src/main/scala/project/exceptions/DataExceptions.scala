import java.io.File
import java.nio.file.{AtomicMoveNotSupportedException, Files, Path, Paths, StandardCopyOption}
import org.apache.spark.sql.SparkSession
import scala.util.{Failure, Success, Try}

object DataExceptions {
  /**
   * Builds a dataset explorer error when the metadata CSV is unavailable.
   * @param csvPath The path supplied to the dataset explorer.
   * @return The error if the path does not refer to a regular file, or None.
   */
  def missingExplorerCsv(csvPath: String): Option[DatasetWarning] = {
    if (Files.isRegularFile(Paths.get(csvPath))) None
    else Some(DatasetWarning("Error", "Dataset", "Input file", csvPath, "Dataset CSV file not found"))
  }

  /**
   * Builds a warning for a metadata row with too few columns.
   * @param lineNumber The line number in the metadata CSV.
   * @param columnCount The number of columns read from the row.
   * @return The warning for the dataset explorer.
   */
  def invalidExplorerRow(lineNumber: Int, columnCount: Int): DatasetWarning =
    DatasetWarning("Warning", "Dataset", "CSV metadata", s"styles.csv:$lineNumber", s"Invalid row: $columnCount columns")

  /**
   * Builds a warning for an image listed in the metadata but missing from the source folder.
   * @param imageId The identifier used to locate the image.
   * @return The warning for the dataset explorer.
   */
  def missingExplorerImage(imageId: String): DatasetWarning =
    DatasetWarning(
      "Warning", "Dataset", "Missing image", s"$imageId.jpg",
      "Image listed in the CSV but not found in the original folder"
    )

  /**
   * Validates that the specified CSV file exists. If it does not exist, logs an error message and terminates the Spark session.
   * @param csvFilePath The path to the CSV file to validate.
   * @param spark The current SparkSession.
   */
  def requireCsvExists(csvFilePath: String, spark: SparkSession): Unit = {
    if (!new File(csvFilePath).exists()) {
      println(s"ERRORE: Il file CSV non è stato trovato al percorso: $csvFilePath")
      spark.stop()
      sys.exit(1)
    }
    println(s"DEBUG: File CSV trovato: $csvFilePath")
  }

  /**
   * Creates the output directory if it does not exist. Logs an error message if the directory cannot be created.
   * @param directory The path to the directory to create.
   * @return True if the directory was created or already exists, false otherwise.
   */
  def createOutputDirectory(directory: Path): Boolean = {
    Try(Files.createDirectories(directory)) match {
      case Success(_) => true
      case Failure(exception) =>
        println(s"ERRORE: Impossibile creare la directory $directory: ${exception.getMessage}")
        false
    }
  }

  /**
   * Moves a temporary file to the final file path, using an atomic move if supported. Falls back to a non-atomic move if necessary.
   * @param temporaryFile The path to the temporary file.
   * @param finalFilePath The path to the final destination file.
   */
  def moveWithAtomicFallback(temporaryFile: Path, finalFilePath: Path): Unit = {
    try {
      Files.move(temporaryFile, finalFilePath, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    } catch {
      case _: AtomicMoveNotSupportedException =>
        Files.move(temporaryFile, finalFilePath, StandardCopyOption.REPLACE_EXISTING)
    }
  }

  /**
   * Executes the provided save operation and logs an error message if it fails.
   * @param finalFilePath The path to the final file being saved.
   * @param save The save operation to execute.
   */
  def reportSaveFailure(finalFilePath: Path)(save: => Unit): Unit = {
    try {
      save
    } catch {
      case exception: Exception =>
        println(s"ERRORE durante il salvataggio del CSV '$finalFilePath': ${exception.getMessage}")
        throw exception
    }
  }

  /**
   * Reads the bytes of an image file from the specified path.
   * @param imagePath The path to the image file.
   * @return An array of bytes representing the image.
   * @throws Exception if reading the image bytes fails.
   */
  def readImageBytes(imagePath: String): Array[Byte] = {
    try {
      Files.readAllBytes(Paths.get(imagePath))
    } catch {
      case e: Exception =>
        println(s"ERROR: Failed to read image bytes for path: $imagePath. Error: ${e.getMessage}")
        throw e
    }
  }

  /**
   * Logs a warning message if no image files were discovered in the specified folder.
   * @param discoveredImages The number of discovered image files.
   * @param folderPath The path to the folder being checked.
   */
  def warnIfNoImages(discoveredImages: Long, folderPath: String): Unit = {
    if (discoveredImages == 0) {
      println(s"DEBUG (DatasetLoader): CRITICAL: No image files found at all in $folderPath. Please verify path and content.")
    }
  }

  /**
   * Reports the size of the BigDL DataSet after transformations. Logs a critical error if the dataset is empty.
   * @param sampleCount The number of samples in the dataset.
   */
  def reportDataSetSize(sampleCount: Long): Unit = {
    if (sampleCount == 0) {
      println("CRITICAL ERROR: BigDL DataSet is empty after transformations. Training cannot proceed.")
    } else {
      println(s"BigDL DataSet successfully created with $sampleCount samples.")
    }
  }
}
