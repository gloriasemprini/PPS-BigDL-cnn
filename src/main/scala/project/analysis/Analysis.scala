import org.apache.spark.sql.{DataFrame, Row, SparkSession}
import org.apache.spark.sql.functions._
import java.nio.file.{Files, Paths}
import java.io.File
import DatasetPaths._
import DataFrameUtils._
import DataframeLoader._
import ImageUtils._
import scala.collection.mutable.ArrayBuffer
import org.apache.spark.sql.types.{IntegerType, StringType}

/**
 * Analysis object for processing and analyzing the dataset.
 */
object Analysis {
  val CLASSES = Constants.CLASSES

  /**
   * Filters the DataFrame to include only the specified article types and processes images accordingly.
   *
   * @param spark SparkSession
   * @param df DataFrame containing the dataset
   * @param showSampleWindows Boolean flag to show sample images in a window
   * @return Filtered DataFrame containing only the specified article types
   */
  def filterArticleImages(spark: SparkSession, df: DataFrame, showSampleWindows: Boolean = true): DataFrame = {
    import spark.implicits._

    println("\n--- Data Processing and Visualization by Category ---")

    val commonSubfolderName = "filtered"

    val targetPath = Paths.get(DatasetPaths.FILTERED_IMG_FOLDER)
    ImageExceptions.createDirectoryIfMissing(targetPath, s"Created common output folder: ${DatasetPaths.FILTERED_IMG_FOLDER}")

    val filteredDf = df.filter(col("articleType").isin(CLASSES: _*)).persist()

    for (cl <- CLASSES) {
      println(s"\nProcessing for Article Type: $cl")

      val cl_df = DataFrameUtils.getDataFrameByArticleType(filteredDf, cl)
      println(s"DataFrame for '$cl' (first 3 rows):")
      cl_df.show(3)
      println(s"Number of articles for '$cl': ${cl_df.count()}")

      ImageUtils.copyImagesToSubfolder(cl_df.select("id"), commonSubfolderName, DatasetPaths.ORIGINAL_IMG_FOLDER, DatasetPaths.DATA_ANALYSIS_FOLDER)
      println(s"Immagini per '$cl' salvate in ${DatasetPaths.FILTERED_IMG_FOLDER}")

      if (showSampleWindows) {
        ImageUtils.showRandomImages(cl_df, num = 15, folder = DatasetPaths.FILTERED_IMG_FOLDER)
        println(s"Visualizzate 15 immagini casuali per '$cl' dalla cartella ${DatasetPaths.FILTERED_IMG_FOLDER}")
      }
    }
    filteredDf.printSchema()
    DataSaver.saveDfAsSingleCsvDirectly(filteredDf, "output_finale.csv")
    filteredDf
  }

  /**
   * Saves images into subfolders based on their base color.
   *
   * @param spark SparkSession
   * @param df DataFrame containing the dataset
   * @param inputFolder Path to the folder containing the original images
   * @param outputPathBase Base path where images will be saved by color
   */
  def saveImagesByColor(spark: SparkSession, df: DataFrame, inputFolder: String, outputPathBase: String): Unit = {
    import spark.implicits._

    println(s"\n--- Saving Images by Base Color ---")
    println(s"Reading from: $inputFolder")
    println(s"Saving to: $outputPathBase")

    val uniqueColors = df.select("baseColour")
                           .distinct()
                           .as[String]
                           .collect()
                           .toSeq

    val baseDirPath = Paths.get(outputPathBase)
    ImageExceptions.createDirectoryIfMissing(baseDirPath, s"Created base output directory: $outputPathBase")

    for (color <- uniqueColors) {
      println(s"Processing images for color: $color")

      val colorDf = df.filter(col("baseColour") === color)
      ImageUtils.copyImagesToSubfolder(colorDf.select("id"), color, inputFolder, outputPathBase)
      
      println(s"Images for color '$color' saved to ${outputPathBase}${color}/")
    }
    println("\n--- Image saving by color completed ---")
  }

  /**
   * Augments the dataset by adding images for underrepresented article types and saves the consolidated dataset.
   *
   * @param spark SparkSession
   * @param initialDf Initial DataFrame containing the dataset
   * @param performSplit Boolean flag to determine if the dataset should be split into train, validation, and test sets
   * @return DataFrame containing the augmented dataset
   */
  def augmentAndAnalyzeDataset(spark: SparkSession, initialDf: DataFrame, performSplit: Boolean = true): DataFrame = {
    import spark.implicits._

    val dfWithCorrectTypes = initialDf
      .withColumn("id", col("id").cast(StringType))
      .withColumn("year", col("year").cast(IntegerType))
    println("DEBUG: DataFrame 'id' colonna convertita a StringType (per ID aumentati) e 'year' a IntegerType.")
    dfWithCorrectTypes.printSchema()

    val sourceForAugmentation = DatasetPaths.SQUARED_IMG_FOLDER
    val consolidatedAugmentedImgFolder = DatasetPaths.CONSOLIDATED_AUGMENTED_IMG_FOLDER

    if (!ImageExceptions.hasAugmentationSource(sourceForAugmentation)) {
      return dfWithCorrectTypes
    }

    ImageExceptions.recreateOutputDirectory(
      Paths.get(consolidatedAugmentedImgFolder),
      s"Pulendo la cartella esistente di immagini consolidate: $consolidatedAugmentedImgFolder"
    )
    println(s"Creata/Pulita la cartella per le immagini consolidate: $consolidatedAugmentedImgFolder")

    println("\n===== Inizio Processo di Data Augmentation e Consolidamento del Dataset per ArticleType =====")

    var currentDf = dfWithCorrectTypes
    
    val articleTypeCountsBeforeProcess = currentDf
      .filter(col("articleType").isin(CLASSES: _*))
      .groupBy("articleType")
      .count()
      .collect()
      .map(row => row.getString(0) -> row.getLong(1))
      .toMap

    println("\nConteggi iniziali per ArticleType (solo classi di interesse):")
    articleTypeCountsBeforeProcess.foreach { case (articleType, count) =>
      println(s" - $articleType: $count")
    }

    val finalSummary = new ArrayBuffer[String]()
    val articleTypeCountsAfterAugmentation = scala.collection.mutable.Map[String, Long]()

    for (articleType <- CLASSES) {
      val articleSummary = new ArrayBuffer[String]()
      articleSummary += s"Accessorio: $articleType"

      println(s"\n--------------------------------------------------")
      println(s"Processo per Accessorio: $articleType")

      val dfForArticleType = currentDf.filter(col("articleType") === articleType)
      val initialCountInDf = dfForArticleType.count()
      
      val originalIdsToCopy = dfForArticleType.select("id")
        .filter(!col("id").contains("_a_"))

      val originalsCount = originalIdsToCopy.count()
      println(s"Copiando $originalsCount immagini originali per '$articleType' da $sourceForAugmentation a $consolidatedAugmentedImgFolder")
      originalIdsToCopy.foreachPartition { rows: Iterator[Row] =>
        rows.foreach { row =>
          val id = row.getAs[String]("id")
          val sourceFile = new File(sourceForAugmentation, s"$id.jpg")
          val destinationFile = new File(consolidatedAugmentedImgFolder, s"$id.jpg")

          if (ImageExceptions.hasSourceImage(sourceFile, s"Avviso: Immagine originale ${sourceFile.getName} non trovata. Saltando la copia.")) {
            ImageExceptions.copyImage(sourceFile, destinationFile.toPath, s"Errore durante la copia di ${sourceFile.getName}")
          }
        }
      }
      
      val currentPhysicalCount = ImageAugmentation.countExistingImagesByArticleType(
        articleType,
        consolidatedAugmentedImgFolder,
        currentDf
      )(spark)

      println(s"Immagini fisiche iniziali copiate per '$articleType' in CONSOLIDATED_AUGMENTED_IMG_FOLDER: ${currentPhysicalCount}")

      if (currentPhysicalCount < Constants.TARGET_COUNT_ARTICLE) {
        println(s"Target (${Constants.TARGET_COUNT_ARTICLE}) non raggiunto per $articleType. Aggiungo immagini via augmentation.")

        val imagesNeeded = Constants.TARGET_COUNT_ARTICLE - currentPhysicalCount
        
        currentDf = ImageAugmentation.addAugmentedImagesByArticleType(
          spark,
          articleType,
          imagesNeeded.toInt,
          sourceForAugmentation,
          consolidatedAugmentedImgFolder,
          currentDf
        )

        val finalCountAfterAugmentation = currentDf.filter(col("articleType") === articleType).count()
        articleTypeCountsAfterAugmentation(articleType) = finalCountAfterAugmentation
        articleSummary += s" - ${currentPhysicalCount} (originali copiate) -> ${finalCountAfterAugmentation} (dopo augmentation)"
      } else {
        println(s"Target (${Constants.TARGET_COUNT_ARTICLE}) raggiunto o superato per $articleType. Nessuna augmentation necessaria.")
        articleTypeCountsAfterAugmentation(articleType) = currentPhysicalCount
        articleSummary += s" - ${currentPhysicalCount} immagini"
      }
      finalSummary += articleSummary.mkString("\n")
    }

    println("\n===== RIEPILOGO FINALE DEL DATASET PER ACCESSORIO =====")
    articleTypeCountsAfterAugmentation.foreach { case (articleType, count) =>
      println(s"Accessorio: $articleType - Immagini totali: $count")
    }
    println("--------------------------------------------------")

    DataSaver.saveDfAsSingleCsvDirectly(currentDf, "augmented_dataset_metadata.csv", DatasetPaths.FINAL_CSV_OUTPUT_FOLDER)

    if (performSplit) {
      splitAndSaveDataset(spark, currentDf)
    }

    currentDf
  }

  /**
   * Splits the dataset into training, validation, and test sets, and saves the images and metadata accordingly.
   *
   * @param spark SparkSession
   * @param df DataFrame containing the dataset to be split
   */
  def splitAndSaveDataset(spark: SparkSession, df: DataFrame): Unit = {
    import spark.implicits._

    println("\n--- Starting Dataset Split: Train, Validation, Test ---")

    
    val trainFolder = Paths.get(DatasetPaths.datasetSplitPath("train"))
    val validationFolder = Paths.get(DatasetPaths.datasetSplitPath("validation"))
    val testFolder = Paths.get(DatasetPaths.datasetSplitPath("test"))

    Seq(trainFolder, validationFolder, testFolder).foreach { folder =>
      ImageExceptions.recreateOutputDirectory(folder, s"Pulendo la cartella esistente: $folder")
      println(s"Creata/Pulita la cartella: ${folder}")
    }

    val trainRatio = 0.7
    val validationRatio = 0.15
    val testRatio = 0.15

    val Array(trainDf, validationDf, testDf) = df
      .randomSplit(Array(trainRatio, validationRatio, testRatio), seed = 42L)

    trainDf.persist()
    validationDf.persist()
    testDf.persist()

    println(s"DataFrame Train Count: ${trainDf.count()}")
    println(s"DataFrame Validation Count: ${validationDf.count()}")
    println(s"DataFrame Test Count: ${testDf.count()}")

    /**
     * Copies images to the target folder and saves the corresponding metadata CSV for the given DataFrame.
     *
     * @param dfToProcess DataFrame containing the dataset to process
     * @param targetBaseFolder Path to the base folder where images will be copied
     * @param setName Name of the dataset split (e.g., "train", "validation", "test")
     */
    def copyImagesAndSaveMetadata(dfToProcess: DataFrame, targetBaseFolder: java.nio.file.Path, setName: String): Unit = {
      println(s"\nCopiando immagini e salvando metadati per il set: $setName")
      val sourceImageFolder = DatasetPaths.CONSOLIDATED_AUGMENTED_IMG_FOLDER

      DataSaver.saveDfAsSingleCsvDirectly(dfToProcess, s"${setName}_dataset_metadata.csv", DatasetPaths.FINAL_CSV_OUTPUT_FOLDER)

      val targetBaseFolderPath = targetBaseFolder.toString
      dfToProcess.select("id", "articleType").foreachPartition { rows: Iterator[Row] =>
        rows.foreach { row =>
          val id = row.getAs[String]("id")
          val articleType = row.getAs[String]("articleType")
          val sourceFile = new File(sourceImageFolder, s"$id.jpg")

          if (ImageExceptions.hasSourceImage(sourceFile, s"Avviso: Immagine ${sourceFile.getName} non trovata in $sourceImageFolder per lo split $setName.")) {
            val targetArticleTypeFolder = Paths.get(targetBaseFolderPath, articleType)
            Files.createDirectories(targetArticleTypeFolder)
            val destinationFile = targetArticleTypeFolder.resolve(s"$id.jpg")
            ImageExceptions.copyImage(sourceFile, destinationFile, s"Errore durante la copia di ${sourceFile.getName} a $destinationFile")
          }
        }
      }
      println(s"Copia immagini per il set $setName completata.")
    }

    copyImagesAndSaveMetadata(trainDf, trainFolder, "train")
    copyImagesAndSaveMetadata(validationDf, validationFolder, "validation")
    copyImagesAndSaveMetadata(testDf, testFolder, "test")

    trainDf.unpersist()
    validationDf.unpersist()
    testDf.unpersist()

    println("\n--- Dataset Split COMPLETED. ---")
  }
}
