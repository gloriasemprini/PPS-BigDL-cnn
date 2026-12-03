import org.apache.spark.sql.DataFrame

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths}
import java.util.UUID
import scala.collection.JavaConverters._

/**
 * Object responsible for saving DataFrames to CSV files.
 */
object DataSaver {

  /**
   * Saves the given DataFrame as a single CSV file in the specified target folder.
   * @param df The DataFrame to save.
   * @param outputFileName The name of the output CSV file.
   * @param targetFolder The target folder where the CSV file will be saved. Defaults to DatasetPaths.DATA_ANALYSIS_FOLDER.
   */
  def saveDfAsSingleCsvDirectly(df: DataFrame, outputFileName: String, targetFolder: String = DatasetPaths.DATA_ANALYSIS_FOLDER): Unit = {
    val finalFilePath = Paths.get(targetFolder, outputFileName)

    if (!DataExceptions.createOutputDirectory(finalFilePath.getParent)) {
      return
    }

    val temporaryFile = finalFilePath.getParent.resolve(
      s".${outputFileName}.${UUID.randomUUID().toString}.tmp"
    )

    try {
      DataExceptions.reportSaveFailure(finalFilePath) {
        val writer = Files.newBufferedWriter(temporaryFile, StandardCharsets.UTF_8)
        try {
          writer.write(df.columns.map(escapeCsv).mkString(","))
          writer.newLine()

          val rows = df.toLocalIterator().asScala
          rows.foreach { row =>
            val values = (0 until row.length).map { index =>
              if (row.isNullAt(index)) "" else escapeCsv(String.valueOf(row.get(index)))
            }
            writer.write(values.mkString(","))
            writer.newLine()
          }
        } finally writer.close()

        DataExceptions.moveWithAtomicFallback(temporaryFile, finalFilePath)
        println(s"DEBUG: DataFrame salvato e aggiornato con successo: $finalFilePath")
      }
    } finally {
      Files.deleteIfExists(temporaryFile)
    }
  }

  /**
   * Escapes a string value for CSV format, handling special characters and null values.
   * @param value The string value to escape.
   * @return The escaped string suitable for CSV.
   */
  private def escapeCsv(value: String): String = {
    val safeValue = Option(value).getOrElse("")
    if (safeValue.exists(character => character == ',' || character == '"' || character == '\n' || character == '\r')) {
      "\"" + safeValue.replace("\"", "\"\"") + "\""
    } else safeValue
  }
}
