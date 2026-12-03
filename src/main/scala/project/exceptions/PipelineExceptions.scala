import java.io.File

object PipelineExceptions {
  /**
   * Requires a file needed by a pipeline stage.
   * @param file The expected file.
   * @param message The error message to use if the file is unavailable.
   * @throws IllegalStateException if the path does not refer to a file.
   */
  def requireArtifactFile(file: File, message: => String): Unit = {
    if (!file.isFile) throw new IllegalStateException(message)
  }

  /**
   * Requires a dataset split directory with at least one entry.
   * @param folder The expected split directory.
   * @param hint The recovery instruction included in the error message.
   * @throws IllegalStateException if the directory is missing, unreadable, or empty.
   */
  def requireSplitDirectory(folder: File, hint: String): Unit = {
    if (!folder.isDirectory || Option(folder.listFiles()).forall(_.isEmpty)) {
      throw new IllegalStateException(s"Folder ${folder.getAbsolutePath} is unavailable. $hint")
    }
  }

  /**
   * Reports that no adapter is registered for the requested phase.
   * @param phase The pipeline phase without a registered adapter.
   * @throws IllegalArgumentException always.
   */
  def missingAdapter(phase: PipelinePhase): Nothing =
    throw new IllegalArgumentException(s"No adapter registered for ${phase.label}")
}
