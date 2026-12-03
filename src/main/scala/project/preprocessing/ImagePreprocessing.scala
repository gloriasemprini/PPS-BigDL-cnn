import com.intel.analytics.bigdl.dllib.feature.dataset.{ByteRecord, Transformer}
import com.intel.analytics.bigdl.dllib.feature.dataset.image.{BGRImgNormalizer, LabeledBGRImage}
import org.opencv.core.{CvType, Mat, MatOfByte, Size}
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.apache.spark.sql.{DataFrame, Row, SparkSession}
import com.intel.analytics.bigdl.dllib.feature.image._
import com.intel.analytics.bigdl.dllib.feature.transform.vision.image.ImageFrame
import com.intel.analytics.bigdl.dllib.tensor.Tensor
import com.intel.analytics.bigdl.dllib.feature.image.ImageBytesToMat
import com.intel.analytics.bigdl.dllib.feature.image.ImageAspectScale
import com.intel.analytics.bigdl.dllib.feature.image.ImageCenterCrop
import com.intel.analytics.bigdl.dllib.feature.image.ImageMatToTensor
import com.intel.analytics.bigdl.dllib.feature.transform.vision.image.ImageFeature
import com.intel.analytics.bigdl.dllib.feature.transform.vision.image.ImageFeature._
import com.intel.analytics.bigdl.dllib.tensor.TensorNumericMath.TensorNumeric.NumericFloat

import org.apache.spark.sql.types._

import java.io.File
import java.nio.file.Paths
import javax.imageio.ImageIO
import java.awt.image.BufferedImage
import java.net.URI

/**
 * Object containing methods for image preprocessing, including resizing, cropping, and saving images.
 */
object ImagePreprocessing {
  /**
   * Resizes and saves images from the original folder to the destination folder, applying preprocessing steps.
   *
   * @param spark The SparkSession to use for DataFrame operations.
   * @param originalFolder The folder containing the original images.
   * @param destinationFolder The folder where processed images will be saved.
   * @param targetWidth The target width for resizing images.
   * @param targetHeight The target height for resizing images.
   * @param reportProgress A function to report progress messages (default is a no-op).
   * @return A DataFrame containing metadata of the processed images.
   */
  def resizeAndSaveImages(spark: SparkSession, originalFolder: String, destinationFolder: String, targetWidth: Int, targetHeight: Int, reportProgress: (String, Boolean) => Unit = (_: String, _: Boolean) => ()): DataFrame = {
    println(s"\n--- Starting image preprocessing (BigDL ImageFrame) from $originalFolder to $destinationFolder ---")

    ImageExceptions.createDirectoryIfMissing(Paths.get(destinationFolder), s"Created destination folder: $destinationFolder")

    val imageSchema = StructType(Array(
      StructField("uri", StringType, nullable = false),
      StructField("height", IntegerType, nullable = false),
      StructField("width", IntegerType, nullable = false),
      StructField("channels", IntegerType, nullable = false),
      StructField("imageTensorData", ArrayType(FloatType), nullable = false)
    ))

    val sourceFiles = Option(new File(originalFolder).listFiles()).getOrElse(Array.empty[File])
      .filter(f => f.isFile && (f.getName.endsWith(".jpg") || f.getName.endsWith(".png")))
    reportProgress(s"Found ${sourceFiles.length} images to load.", false)
    val imagePaths = sourceFiles.map(_.getAbsolutePath)
      .mkString(",")

    if (!ImageExceptions.hasImagePaths(imagePaths, originalFolder, reportProgress)) {
      return spark.createDataFrame(spark.sparkContext.emptyRDD[Row], imageSchema)
    }

    val imageFrame = ImageFrame.read(imagePaths, spark.sparkContext)

    val loadedImages = imageFrame.toDistributed().rdd.count()
    println(s"Successfully loaded $loadedImages image URIs into ImageFrame for processing.")
    reportProgress(s"Successfully loaded $loadedImages images into the BigDL engine.", false)


    val preprocessingPipeline =
      ImageBytesToMat() ->
      ImageAspectScale(targetHeight max targetWidth, -1) ->
      ImageCenterCrop(targetWidth, targetHeight) ->
      ImageMatToTensor()

    val transformedImageFrame = imageFrame.transform(preprocessingPipeline)
    reportProgress(
      s"Transformations configured: aspect-ratio resizing, ${targetWidth}x${targetHeight} crop and tensor conversion.",
      false
    )

    val processedImageFeaturesRDD = transformedImageFrame.toDistributed().rdd
    val savedImages = spark.sparkContext.longAccumulator("preprocessing-saved-images")
    val skippedImages = spark.sparkContext.longAccumulator("preprocessing-skipped-images")
    reportProgress("Distributed processing and image saving in progress...", false)

    processedImageFeaturesRDD.foreachPartition { partitionOfImageFeatures =>
      var partitionImagesSaved = 0
      partitionOfImageFeatures.foreach { imageFeature =>
        val uri = imageFeature.uri()
        val tensor: Tensor[Float] = imageFeature(ImageFeature.imageTensor).asInstanceOf[Tensor[Float]]

        if (ImageExceptions.hasUsableTensor(tensor)) {
          val channels = if (tensor.nDimension() == 3) tensor.size(1) else 1
          val height = if (tensor.nDimension() == 3) tensor.size(2) else tensor.size(1)
          val width = if (tensor.nDimension() == 3) tensor.size(3) else tensor.size(2)

          val actualElements = tensor.nElement().toLong

          if (ImageExceptions.hasValidShape(channels, height, width, actualElements)) {
            val reconstructedTensor = tensor.contiguous().view(Array(channels, height, width))
            val bufferedImage = new BufferedImage(width, height, if (channels == 3) BufferedImage.TYPE_INT_RGB else BufferedImage.TYPE_BYTE_GRAY)

            for (h <- 0 until height) {
              for (w <- 0 until width) {
                val r = if (channels == 3) reconstructedTensor.valueAt(3, h + 1, w + 1).toInt else reconstructedTensor.valueAt(1, h + 1, w + 1).toInt
                val g = if (channels == 3) reconstructedTensor.valueAt(2, h + 1, w + 1).toInt else r
                val b = if (channels == 3) reconstructedTensor.valueAt(1, h + 1, w + 1).toInt else r

                val red = math.max(0, math.min(255, r))
                val green = math.max(0, math.min(255, g))
                val blue = math.max(0, math.min(255, b))

                val rgb = (red << 16) | (green << 8) | blue
                bufferedImage.setRGB(w, h, rgb)
              }
            }

            val outputFileName = new File(new URI(uri)).getName
            val destinationFile = new File(destinationFolder, outputFileName)
            ImageIO.write(bufferedImage, "jpg", destinationFile)
            partitionImagesSaved += 1
            savedImages.add(1L)
          } else {
            skippedImages.add(1L)
            ImageExceptions.warnInvalidShape(uri, channels, height, width, actualElements)
          }
        } else {
          skippedImages.add(1L)
          ImageExceptions.warnInvalidTensor(uri)
        }
      }
      println(s"BigDL: Executor finished processing and saving $partitionImagesSaved images in its partition.")
    }
    println(s"BigDL Preprocessing: All images written to $destinationFolder in a distributed manner.")
    reportProgress(s"Successfully saved ${savedImages.value} processed images.", false)
    ImageExceptions.reportSkippedImages(skippedImages.value, reportProgress)

    val metadataRDD = processedImageFeaturesRDD.map { imageFeature =>
      val uri = imageFeature.uri()
      val tensor: Tensor[Float] = imageFeature(ImageFeature.imageTensor).asInstanceOf[Tensor[Float]]

      var height = 0
      var width = 0
      var channels = 0
      var tensorData: Array[Float] = Array.empty[Float]

      if (ImageExceptions.hasUsableTensor(tensor)) {
        channels = if (tensor.nDimension() == 3) tensor.size(1) else 1
        height = if (tensor.nDimension() == 3) tensor.size(2) else tensor.size(1)
        width = if (tensor.nDimension() == 3) tensor.size(3) else tensor.size(2)
        if (ImageExceptions.hasPositiveDimensions(channels, height, width)) {
            tensorData = tensor.storage().array()
        }
      }
      Row(uri, height, width, channels, tensorData.toSeq)
    }

    val validMetadataRDD = metadataRDD.filter { row =>
        val height = row.getInt(1)
        val width = row.getInt(2)
        val channels = row.getInt(3)
        val tensorDataSeq: Seq[Float] = row.get(4) match {
          case arr: Array[Float] => arr.toSeq
          case seq: scala.collection.Seq[Float] @unchecked => seq
          case other => Seq.empty[Float]
        }
        val tensorDataLength = tensorDataSeq.length

        ImageExceptions.hasValidShape(channels, height, width, tensorDataLength)
    }
    reportProgress("Checking dimensions and building metadata...", false)

    if (!ImageExceptions.hasValidMetadata(validMetadataRDD.isEmpty())) {
      return spark.createDataFrame(spark.sparkContext.emptyRDD[Row], imageSchema)
    }

    val processedDF = spark.createDataFrame(validMetadataRDD, imageSchema)

    processedDF.cache()
    reportProgress("Valid metadata created; completing the checkpoint...", false)

    println("\nSchema for processed images metadata DataFrame:")
    processedDF.printSchema()

    processedDF
  }

  /**
   * A Transformer that preprocesses images by decoding, resizing, converting to BGR format, and normalizing them.
   *
   * @param mean The mean value for normalization.
   * @param std The standard deviation value for normalization.
   * @param imageWidth The target width for resizing images.
   * @param imageHeight The target height for resizing images.
   */
  final class NormalizedImageTransformer(mean: Float, std: Float, imageWidth: Int, imageHeight: Int)
    extends Transformer[ByteRecord, LabeledBGRImage] {

    private val bgrImgNormalizer = new BGRImgNormalizer(
      mean.toDouble, mean.toDouble, mean.toDouble,
      std.toDouble, std.toDouble, std.toDouble
    )

    /**
     * Applies the preprocessing steps to an iterator of ByteRecord, returning an iterator of LabeledBGRImage.
     *
     * @param prev An iterator of ByteRecord containing image data and labels.
     * @return An iterator of LabeledBGRImage after preprocessing.
     */
    override def apply(prev: Iterator[ByteRecord]): Iterator[LabeledBGRImage] = {
      prev.map(byteRecord => {
        val labelFloat = byteRecord.label
        val imageDataBytes = byteRecord.data

        val matOfByte = new MatOfByte(imageDataBytes: _*)
        val originalMat = Imgcodecs.imdecode(matOfByte, Imgcodecs.IMREAD_COLOR)
        matOfByte.release()

        ImageExceptions.requireDecodedImage(originalMat)

        val resizedMat = new Mat()
        Imgproc.resize(originalMat, resizedMat, new Size(imageWidth, imageHeight), 0, 0, Imgproc.INTER_LINEAR)
        originalMat.release()

        val numChannels = resizedMat.channels()
        val numRows = resizedMat.rows()
        val numCols = resizedMat.cols()
        val bgrImageContent = new Array[Float](numRows * numCols * numChannels)

        if (resizedMat.`type`() != CvType.CV_32FC3) {
          val floatMat = new Mat()
          resizedMat.convertTo(floatMat, CvType.CV_32FC3)
          floatMat.get(0, 0, bgrImageContent)
          floatMat.release()
        } else {
          resizedMat.get(0, 0, bgrImageContent)
        }
        resizedMat.release()

        val labeledBGRImage = new LabeledBGRImage(
          bgrImageContent,
          numCols,
          numRows,
          labelFloat
        )

        bgrImgNormalizer.apply(Iterator(labeledBGRImage)).next()
      })
    }
  }
}
