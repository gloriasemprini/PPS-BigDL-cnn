import com.intel.analytics.bigdl.dllib.feature.dataset.{ByteRecord, DataSet, DistributedDataSet, MiniBatch, SampleToMiniBatch}
import com.intel.analytics.bigdl.dllib.feature.dataset.image.BGRImgToSample
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions.{col, regexp_extract, regexp_replace, udf}

import java.nio.file.{Files, Paths}
import scala.collection.JavaConverters._

object DatasetLoader {

  val classMapping: Map[String, Float] = Analysis.CLASSES.zipWithIndex.map {
    case (cls, idx) => cls -> (idx.toFloat + 1.0f)
  }.toMap

  /**
   * Loads images from the specified folder, preprocesses them, and prepares a BigDL dataset.
   *
   * @param spark The SparkSession to use for loading and processing data.
   * @param folderPath The path to the folder containing image files.
   * @param batchSize The size of each mini-batch for training.
   * @return A DistributedDataSet of MiniBatch[Float] ready for training.
   */
  def loadAndPrepareDataset(spark: SparkSession, folderPath: String, batchSize: Int): DistributedDataSet[MiniBatch[Float]] = {
    import spark.implicits._

    println(s"DEBUG (DatasetLoader): Current Working Directory: ${Paths.get("").toAbsolutePath}")
    println(s"DEBUG (DatasetLoader): Attempting to load images from: $folderPath")

    val imagePaths = {
      val paths = Files.walk(Paths.get(folderPath))
      try {
        paths.iterator().asScala
          .filter(Files.isRegularFile(_))
          .filter { path =>
            val normalizedName = path.toString.toLowerCase
            normalizedName.endsWith(".jpg") || normalizedName.endsWith(".png")
          }
          .map(_.toAbsolutePath.toString)
          .toVector
      } finally {
        paths.close()
      }
    }

    val imagePathDf = spark.createDataset(imagePaths)
      .toDF("image_uri")
      .repartition(spark.sparkContext.defaultParallelism)
      .persist()

    val discoveredImageCount = imagePathDf.count()
    println(s"DEBUG (DatasetLoader): Found $discoveredImageCount image files in $folderPath.")

    DataExceptions.warnIfNoImages(discoveredImageCount, folderPath)
    println("DEBUG (DatasetLoader): Schema of imagePathDf:")
    imagePathDf.printSchema()
    println(s"DEBUG (DatasetLoader): Count of imagePathDf: ${imagePathDf.count()}")

    val normalizedImagePathDf = imagePathDf.withColumn(
      "normalized_image_uri",
      regexp_replace(col("image_uri"), "\\\\", "/")
    )
    
    val imageMetadataDf = normalizedImagePathDf
      .withColumn("id_str", regexp_extract(col("normalized_image_uri"), "/(\\d+)(?:_a_\\d+)?\\.(?:jpg|png)$", 1)) 
      .withColumn("articleType", regexp_extract(col("normalized_image_uri"), "/(?:train|validation|test)/([^/]+)/[^/]+\\.(?:jpg|png)$", 1))


    println("DEBUG (DatasetLoader): Schema after id_str and articleType extraction:")
    imageMetadataDf.printSchema()
    println(s"DEBUG (DatasetLoader): Count after id_str and articleType extraction: ${imageMetadataDf.count()}")

    val supportedImagesDf = imageMetadataDf
      .filter(col("articleType").isin(Analysis.CLASSES: _*))

    println(s"DEBUG (DatasetLoader): Count after filtering by Analysis.CLASSES: ${supportedImagesDf.count()}")

    val labeledImagePathsDf = supportedImagesDf
      .withColumn("label_float", udf((articleType: String) => classMapping.getOrElse(articleType, 0.0f)).apply(col("articleType")))
      .filter(col("label_float") =!= 0.0f)
      .select("image_uri", "label_float")
      .persist()

    println(s"Loaded ${labeledImagePathsDf.count()} images and labels from $folderPath for BigDL dataset.")
    imagePathDf.unpersist()

    val imageByteRecords = labeledImagePathsDf.rdd.mapPartitions { rows =>
      rows.map { row =>
        val imagePath = row.getAs[String]("image_uri")
        val label = row.getAs[Float]("label_float")
        ByteRecord(DataExceptions.readImageBytes(imagePath), label)
      }
    }

    val miniBatchDataset = DataSet.rdd(imageByteRecords).transform(
      new ImagePreprocessing.NormalizedImageTransformer(127.5f, 127.5f, Constants.IMAGE_SIZE, Constants.IMAGE_SIZE) ->
      new BGRImgToSample(toRGB = true) ->
      SampleToMiniBatch(batchSize)
    )

    DataExceptions.reportDataSetSize(miniBatchDataset.size())

    return miniBatchDataset.toDistributed()
  }
}
