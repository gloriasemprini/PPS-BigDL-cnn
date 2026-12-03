import java.nio.file.{FileSystems, Paths}

/**
 * Object containing paths to various dataset directories and files used in the project.
 */
object DatasetPaths {
  private val separator: String = FileSystems.getDefault.getSeparator

  private val datasetRoot = Paths.get(System.getProperty("user.dir"), "dataset")
  private val analysisRoot = datasetRoot.resolve("data_analysis")
  private val splitRoot = datasetRoot.resolve("final_dataset_split")

  val ORIGINAL_IMG_FOLDER: String = datasetRoot.resolve("images").toString + separator
  val RAW_DATA_PATH: String = datasetRoot.resolve("styles.csv").toString
  val DATA_ANALYSIS_FOLDER: String = analysisRoot.toString + separator
  val FILTERED_IMG_FOLDER: String = analysisRoot.resolve("filtered").toString + separator
  val SQUARED_IMG_FOLDER: String = analysisRoot.resolve("squared").toString + separator
  val COLOR_IMG_FOLDER: String = analysisRoot.resolve("color").toString + separator
  val FINAL_SPLIT_DATASET_ROOT: String = splitRoot.toString + separator
  val CONSOLIDATED_AUGMENTED_IMG_FOLDER: String = datasetRoot.resolve("consolidated_augmented_images").toString + separator
  val FINAL_CSV_OUTPUT_FOLDER: String = datasetRoot.resolve("output_metadata").toString + separator
  val MODELS_DIR: String = datasetRoot.resolve("models").toString + separator
  val LOG_DIR: String = datasetRoot.resolve("logs").toString + separator

  /**
   * Returns the path to a specific dataset split folder.
   * @param splitName The name of the dataset split (e.g., "train", "test", "validation").
   * @return The path to the specified dataset split folder as a String.
   */
  def datasetSplitPath(splitName: String): String =
    splitRoot.resolve(splitName).toString

  /**
   * Returns the path to a specific dataset split folder for a given article type.
   * @param splitName The name of the dataset split (e.g., "train", "test", "validation").
   * @param articleType The article type for which to get the dataset split folder.
   * @return The path to the specified dataset split folder for the given article type as a String.
   */
  def getDatasetFolderFilePath(fileName: String): String = {
    Paths.get(datasetRoot.toString, fileName).toString
  }

  /**
   * Returns the path to an image file within a specified folder.
   * @param imageId The ID of the image for which to get the path.
   * @param folder The folder in which the image is located.
   * @return The path to the specified image file as a String.
   */
  def getImagePath(imageId: String, folder: String = ORIGINAL_IMG_FOLDER): String = {
    Paths.get(folder, s"$imageId.jpg").toString
  }
}
