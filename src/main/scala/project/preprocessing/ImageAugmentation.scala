import org.apache.spark.sql.{DataFrame, Row, SparkSession}
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._

import java.awt.Color
import java.awt.image.BufferedImage
import java.io.File
import java.nio.file.{Files, Paths}
import javax.imageio.ImageIO

object ImageAugmentation {

  /**
   * Filters a DataFrame based on the value of a specific column.
   * @param df The DataFrame to filter.
   * @param columnName The name of the column to filter on.
   * @param value The value to match in the specified column.
   * @return A new filtered DataFrame.
   */
  def filterByArticleTypes(df: DataFrame, articleTypes: Seq[String]): DataFrame = {
    df.filter(col("articleType").isin(articleTypes: _*))
  }

  /**
   * Returns the count of existing images for a specific article type in the given folder.
   * @param articleType The article type to check.
   * @param folder The folder where images are stored.
   * @param df The DataFrame containing article information.
   * @param spark The SparkSession to use for DataFrame operations.
   * @return The count of existing images for the specified article type.
   */
  def countExistingImagesByArticleType(articleType: String, folder: String, df: DataFrame)(implicit spark: SparkSession): Long = {
    import spark.implicits._

    val articleTypeImageIds = df.filter(col("articleType") === articleType)
      .select("id")
      .as[String]
      .collect()
      .toSet

    val trainingSetDir = new File(folder)
    if (!ImageExceptions.isTrainingSetDirectory(trainingSetDir)) {
      return 0L
    }

    val trainingImageIds = trainingSetDir.listFiles()
      .filter(f => f.isFile && f.getName.endsWith(".jpg"))
      .map(f => f.getName.dropRight(4))
      .toSet

    trainingImageIds.intersect(articleTypeImageIds).size.toLong
  }

  /**
   * Augments an image by rotating it by a specified angle.
   * @param image The original BufferedImage to augment.
   * @param angle The angle in degrees to rotate the image.
   * @return A new BufferedImage that is the rotated version of the original image.
   */
  def rotateImage(image: BufferedImage, angle: Double): BufferedImage = {
    val transform = new java.awt.geom.AffineTransform()
    transform.rotate(Math.toRadians(angle), image.getWidth / 2.0, image.getHeight / 2.0)
    val bounds = transform
      .createTransformedShape(new java.awt.Rectangle(0, 0, image.getWidth, image.getHeight))
      .getBounds()

    val augmentedImage = new BufferedImage(bounds.width, bounds.height, image.getType)
    val graphics = augmentedImage.createGraphics()
    graphics.setColor(Color.WHITE)
    graphics.fillRect(0, 0, bounds.width, bounds.height)
    graphics.translate((bounds.width - image.getWidth) / 2, (bounds.height - image.getHeight) / 2)
    graphics.transform(transform)
    graphics.drawImage(image, 0, 0, null)
    graphics.dispose()
    augmentedImage
  }

  /**
   * Adds augmented images for a specific article type to the dataset, if needed.
   * @param spark The SparkSession to use for DataFrame operations.
   * @param articleType The article type for which to add augmented images.
   * @param imagesNeeded The number of augmented images needed.
   * @param sourceFolder The folder containing the original images.
   * @param destinationFolder The folder where augmented images will be saved.
   * @param currentDf The current DataFrame containing image metadata.
   * @return A new DataFrame that includes the original and newly augmented images.
   */
  def addAugmentedImagesByArticleType(spark: SparkSession, articleType: String, imagesNeeded: Int, sourceFolder: String, destinationFolder: String, currentDf: DataFrame): DataFrame = {
    import spark.implicits._

    if (!ImageExceptions.needsAugmentation(imagesNeeded, articleType)) {
      return currentDf
    }

    println(s"Generando $imagesNeeded immagini aumentate per $articleType in parallelo...")

    val originalImagesDf = currentDf.filter(
      (col("articleType") === articleType) && !col("id").contains("_a_")
    ).withColumn(
      "_sourceIndex",
      row_number().over(Window.orderBy(col("id"))) - 1
    )

    val originalImageCount = originalImagesDf.count()
    if (!ImageExceptions.hasOriginalImages(originalImageCount, articleType)) {
      return currentDf
    }

    Files.createDirectories(Paths.get(destinationFolder))

    val augmentationTasks = spark.range(imagesNeeded.toLong)
      .withColumnRenamed("id", "_augmentationIndex")
      .withColumn("_sourceIndex", pmod(col("_augmentationIndex"), lit(originalImageCount)))
      .join(originalImagesDf, Seq("_sourceIndex"))
      .select((currentDf.columns.map(col) :+ col("_augmentationIndex")): _*)

    val idIndex = currentDf.schema.fieldIndex("id")
    val columnCount = currentDf.columns.length

    val augmentedImageRows = augmentationTasks.rdd.mapPartitions { rows =>
      rows.flatMap { taskRow =>
        val sourceId = taskRow.getAs[String]("id")
        val augmentationIndex = taskRow.getAs[Long]("_augmentationIndex")
        val sourcePath = Paths.get(sourceFolder, s"$sourceId.jpg")

        ImageExceptions.skipOnFailure(sourcePath) {
          ImageExceptions.readOriginalImage(sourcePath).map { originalImage =>
            val augmentedImage = rotateImage(originalImage, Constants.ROTATION_ANGLE)
            val augmentedId = s"${sourceId}_a_$augmentationIndex"
            val destinationPath = Paths.get(destinationFolder, s"$augmentedId.jpg")
            ImageIO.write(augmentedImage, "jpg", destinationPath.toFile)

            val values = taskRow.toSeq.take(columnCount).toArray
            values(idIndex) = augmentedId
            Row.fromSeq(values)
          }
        }
      }
    }

    val augmentedImagesDf = spark.createDataFrame(augmentedImageRows, currentDf.schema).persist()
    val generatedImageCount = augmentedImagesDf.count()

    if (ImageExceptions.hasGeneratedImages(generatedImageCount, articleType)) {
      currentDf.union(augmentedImagesDf)
    } else {
      augmentedImagesDf.unpersist()
      currentDf
    }
  }
}
