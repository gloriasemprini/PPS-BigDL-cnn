import org.apache.spark.sql.{DataFrame, Row}
import org.apache.spark.sql.functions._
import scala.util.Random
import java.io.File
import java.nio.file.{Files, Paths}
import javax.imageio.ImageIO
import java.awt.Image
import com.intel.analytics.bigdl.dllib.tensor.Tensor
import javax.swing.{ImageIcon, JFrame, JLabel, JPanel, JButton, SwingUtilities, SwingConstants}
import java.awt.BorderLayout
import java.awt.Dimension

import DatasetPaths._
import java.awt.image.BufferedImage
import java.awt.GridLayout
import com.intel.analytics.bigdl.dllib.feature.dataset.MiniBatch
import org.apache.log4j.Logger

object ImageUtils {
  val logger: Logger = Logger.getLogger(getClass.getName)
  
  /**
   * Constructs the file path for an image based on its ID and the base folder.
   * @param id The unique identifier of the image.
   * @param baseFolder The base folder where images are stored.
   * @return The full file path to the image.
   */
  def copyImagesToSubfolder(ids: Seq[String], subfolderName: String, inputBaseFolder: String, outputBaseFolder: String): Unit = {
    val outputBasePath = Paths.get(outputBaseFolder)
    ImageExceptions.createDirectoryIfMissing(outputBasePath, s"Created main output folder: $outputBaseFolder")

    val targetSubfolderPath = Paths.get(outputBaseFolder, subfolderName)
    ImageExceptions.createDirectoryIfMissing(targetSubfolderPath, s"Created subfolder: $targetSubfolderPath")

    ids.foreach { id =>
      val inputPath = Paths.get(getImagePath(id, inputBaseFolder))
      val outputPath = Paths.get(targetSubfolderPath.toString, s"$id.jpg")

      ImageExceptions.copyImageIfPresent(id, inputPath, outputPath)
    }
    println(s"Saved ${ids.size} images to subfolder: ${targetSubfolderPath.toString}")
  }

  /**
   * Constructs the file path for an image based on its ID and the base folder.
   * @param id The unique identifier of the image.
   * @param baseFolder The base folder where images are stored.
   * @return The full file path to the image.
   */
  def copyImagesToSubfolder(idsDf: DataFrame, subfolderName: String, inputBaseFolder: String, outputBaseFolder: String): Unit = {
    val targetSubfolderPath = Paths.get(outputBaseFolder, subfolderName)
    Files.createDirectories(targetSubfolderPath)
    val targetSubfolderPathString = targetSubfolderPath.toString

    idsDf.select(col("id").cast("string").as("id")).foreachPartition { rows: Iterator[Row] =>
      rows.foreach { row =>
        val id = row.getAs[String]("id")
        val inputPath = Paths.get(getImagePath(id, inputBaseFolder))
        val outputPath = Paths.get(targetSubfolderPathString, s"$id.jpg")

        ImageExceptions.copyImageIfPresent(id, inputPath, outputPath)
      }
    }
  }

  /**
   * Displays a random selection of images from a DataFrame.
   * @param df The DataFrame containing image IDs.
   * @param num The number of images to display.
   * @param folder The folder where images are stored.
   */
  def showRandomImages(df: DataFrame, num: Int = 15, folder: String): Unit = {
    import df.sparkSession.implicits._

    val distinctImageIds = df.select("id")
                     .distinct()
                     .as[String]
                     .collect()

    val selectedImageIds = if (distinctImageIds.size > num) {
      Random.shuffle(distinctImageIds.toList).take(num)
    } else {
      distinctImageIds.toList
    }

    if (!ImageExceptions.hasImageIds(selectedImageIds, "No image IDs available for visualization.")) {
      return
    }

    showImagesById(selectedImageIds, folder)
  }

  /**
   * Displays images based on their IDs from a specified folder.
   * @param ids A sequence of image IDs to display.
   * @param folder The folder where images are stored.
   */
  def showImagesById(ids: Seq[String], folder: String): Unit = {
    if (!ImageExceptions.hasImageIds(ids, "No image IDs provided for visualization.")) {
      return
    }

    val imagesPerRow = 5
    val numRows = (ids.length + imagesPerRow - 1) / imagesPerRow

    val frame = new JFrame("Sampled Images")
    frame.setDefaultCloseOperation(javax.swing.WindowConstants.DISPOSE_ON_CLOSE)
    frame.setLayout(new BorderLayout())

    val mainPanel = new JPanel()
    mainPanel.setLayout(new java.awt.GridLayout(numRows, imagesPerRow, 5, 5))

    ids.foreach { id =>
      val imagePath = getImagePath(id, folder)
      val imageFile = new File(imagePath)
      val imageLabel = new JLabel()
      
      ImageExceptions.handleImageLoading(id, imageFile) {
        val originalImage = ImageIO.read(imageFile)
        val scaledImage = originalImage.getScaledInstance(120, 120, Image.SCALE_SMOOTH)
        imageLabel.setIcon(new ImageIcon(scaledImage))
        imageLabel.setText(s"ID: $id")
        imageLabel.setHorizontalTextPosition(SwingConstants.CENTER)
        imageLabel.setVerticalTextPosition(SwingConstants.BOTTOM)
      }(
        onMissing = imageLabel.setText(s"Image not found:\nID: $id"),
        onError = message => {
          imageLabel.setText(s"Error: $id\n(${message.take(30)}...)")
          imageLabel.setToolTipText(s"Error loading $id: $message")
        }
      )
      mainPanel.add(imageLabel)
    }

    val scrollPane = new javax.swing.JScrollPane(mainPanel)
    frame.add(scrollPane, BorderLayout.CENTER)

    val closeButton = new JButton("Close")
    closeButton.addActionListener(_ => frame.dispose())
    val buttonPanel = new JPanel()
    buttonPanel.add(closeButton)
    frame.add(buttonPanel, BorderLayout.SOUTH)

    frame.pack()
    frame.setVisible(true)
    frame.setLocationRelativeTo(null)
  }

  /**
   * Converts a Tensor[Float] representing an image into a BufferedImage.
   * @param imageTensor The input tensor with shape (C, H, W) or (1, C, H, W).
   * @param applyNormalization Whether to apply normalization to the pixel values.
   * @return A BufferedImage representation of the input tensor.
   */
  def toBufferedImage(imageTensor: Tensor[Float], applyNormalization: Boolean = true): BufferedImage = {    val channels = imageTensor.size(1)
    val height = imageTensor.size(2)
    val width = imageTensor.size(3)

    if (!ImageExceptions.hasSupportedChannelCount(channels, logger)) {
      return new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB)
    }

    val imageType = if (channels == 3) BufferedImage.TYPE_INT_RGB else BufferedImage.TYPE_BYTE_GRAY
    val image = new BufferedImage(width, height, imageType)

    if (channels == 1) {
      val grayscalePixels = imageTensor.squeeze().contiguous().storage().array()
      for (y <- 0 until height) {
        for (x <- 0 until width) {
          val originalValue = grayscalePixels(y * width + x)
          val gray = if (applyNormalization) {
            ((originalValue + 1.0f) / 2.0f * 255.0f).toInt.max(0).min(255)
          } else {
            originalValue.toInt.max(0).min(255)
          }
          image.setRGB(x, y, (gray << 16) | (gray << 8) | gray)
        }
      }
    } else {
      val redChannel = imageTensor.select(1, 1).squeeze().contiguous().storage().array()
      val greenChannel = imageTensor.select(1, 2).squeeze().contiguous().storage().array()
      val blueChannel = imageTensor.select(1, 3).squeeze().contiguous().storage().array()

      for (y <- 0 until height) {
        for (x <- 0 until width) {
          val pixelIndex = y * width + x
          val rOriginal = redChannel(pixelIndex)
          val gOriginal = greenChannel(pixelIndex)
          val bOriginal = blueChannel(pixelIndex)

          val r = if (applyNormalization) {
            ((rOriginal + 1.0f) / 2.0f * 255.0f).toInt.max(0).min(255)
          } else {
            rOriginal.toInt.max(0).min(255)
          }
          val g = if (applyNormalization) {
            ((gOriginal + 1.0f) / 2.0f * 255.0f).toInt.max(0).min(255)
          } else {
            gOriginal.toInt.max(0).min(255)
          }
          val b = if (applyNormalization) {
            ((bOriginal + 1.0f) / 2.0f * 255.0f).toInt.max(0).min(255)
          } else {
            bOriginal.toInt.max(0).min(255)
          }
          
          val rgb = (r << 16) | (g << 8) | b
          image.setRGB(x, y, rgb)
        }
      }
    }
    image
  }

  /**
   * Converts a batch of image tensors into a sequence of BufferedImages.
   * @param imageTensorBatch The input tensor batch with shape (N, C, H, W) or (C, H, W).
   * @param applyNormalization Whether to apply normalization to the pixel values.
   * @return A sequence of BufferedImages representing the input tensor batch.
   */
  def batchToBufferedImages(imageTensorBatch: Tensor[Float], applyNormalization: Boolean = true): Seq[BufferedImage] = {
    val dimensions = imageTensorBatch.nDimension()
    ImageExceptions.requireSupportedTensorDimensions(dimensions, logger)
    val numImages = if (dimensions == 4) imageTensorBatch.size(1) else 1
    for (i <- 1 to numImages) yield {
      val singleImageTensor = if (dimensions == 4) {
        imageTensorBatch.select(1, i).contiguous()
      } else {
        imageTensorBatch.contiguous()
      }
      toBufferedImage(singleImageTensor, applyNormalization)
    }
  }

  /**
   * Displays a grid of images in a Swing window.
   * @param generatedImages A sequence of BufferedImages to display.
   * @param nrows The number of rows in the grid.
   * @param ncols The number of columns in the grid.
   * @param noSpaceBetweenPlots Whether to remove space between images.
   * @param title The title of the window.
   */
  def showImageGrid(generatedImages: Seq[BufferedImage], nrows: Int, ncols: Int, noSpaceBetweenPlots: Boolean = false, title: String = "Generated Images"): Unit = SwingUtilities.invokeLater { () =>
    val frame = new JFrame(title)
    frame.setDefaultCloseOperation(javax.swing.WindowConstants.DISPOSE_ON_CLOSE)

    val hgap = if (noSpaceBetweenPlots) 0 else 5
    val vgap = if (noSpaceBetweenPlots) 0 else 5

    val panel = new JPanel(new GridLayout(nrows, ncols, hgap, vgap))

    generatedImages.take(nrows * ncols).foreach { img =>
      val label = new JLabel(new ImageIcon(img))
      panel.add(label)
    }

    frame.add(panel)
    frame.pack()
    frame.setLocationRelativeTo(null)
    frame.setVisible(true)
  }

  /**
   * Displays a grid of labeled images in a Swing window.
   * @param images A sequence of BufferedImages to display.
   * @param labels A sequence of labels for each image.
   * @param rows The number of rows in the grid.
   * @param cols The number of columns in the grid.
   * @param title The title of the window.
   */
  def showLabeledImageGrid(images: Seq[BufferedImage], labels: Seq[String], rows: Int, cols: Int, title: String = "Generated Images with Labels"): Unit = SwingUtilities.invokeLater { () =>
    val frame = new JFrame(title)
    frame.setDefaultCloseOperation(javax.swing.WindowConstants.DISPOSE_ON_CLOSE)

    val panel = new JPanel(new GridLayout(rows, cols, 5, 5))

    val numToDisplay = Math.min(images.size, rows * cols)

    for (i <- 0 until numToDisplay) {
      val img = images(i)
      val labelText = if (i < labels.size) labels(i) else "N/A"

      val imgLabel = new JLabel()
      imgLabel.setIcon(new ImageIcon(img))
      imgLabel.setText(s"<html><center>Colour: ${labelText}</center></html>")
      imgLabel.setHorizontalTextPosition(SwingConstants.CENTER)
      imgLabel.setVerticalTextPosition(SwingConstants.BOTTOM)
      val imgPanel = new JPanel(new BorderLayout())
      imgPanel.add(imgLabel, BorderLayout.CENTER)
      panel.add(imgPanel)
    }

    frame.add(panel)
    frame.pack()
    frame.setLocationRelativeTo(null)
    frame.setVisible(true)
  }

  /**
   * Displays a batch of images from a generator of Tensor[Float].
   * @param generator An iterator that generates batches of image tensors.
   * @param numImagesToPlot The number of images to display from the first batch.
   */
  def showImagesFromTensorBatch(generator: Iterator[Tensor[Float]], numImagesToPlot: Int = 5): Unit = {
    if (!ImageExceptions.hasImageBatch(generator, "generator")) {
      return
    }

    val batchTensor = generator.next()

    val numImagesInBatch = batchTensor.size(1)
    val displayImageCount = Math.min(numImagesInBatch, numImagesToPlot)

    val bufferedImages = (0 until displayImageCount).map { i =>
      val singleImageTensor = batchTensor.select(1, i + 1)
      toBufferedImage(singleImageTensor)
    }

    SwingUtilities.invokeLater { () =>
      showImageGrid(bufferedImages, 1, displayImageCount, title = "Provided Images")
    }

    println(s"Images shape (numImages, channels, height, width): (${numImagesInBatch}, ${batchTensor.size(2)}, ${batchTensor.size(3)}, ${batchTensor.size(4)})")
  }

  /**
   * Displays a batch of images and their corresponding labels from a MiniBatch[Float].
   * @param dataProvider An iterator that provides MiniBatch[Float] containing images and labels.
   * @param articleClassLabels A mapping from article class indices to their string labels.
   * @param colorClassLabels A mapping from color class indices to their string labels.
   * @param numImagesToPlot The number of images to display from the first batch.
   */
  def showLabeledImagesFromMiniBatch(dataProvider: Iterator[MiniBatch[Float]], articleClassLabels: Map[Int, String], colorClassLabels: Map[Int, String], numImagesToPlot: Int = 5): Unit = {
    if (!ImageExceptions.hasImageBatch(dataProvider, "data provider")) {
      return
    }

    val batch = dataProvider.next()
    val imagesTensor = batch.getInput().toTensor[Float]
    val labelsTensor = batch.getTarget().toTensor[Float]

    val numImagesInBatch = imagesTensor.size(1)
    val displayImageCount = Math.min(numImagesInBatch, numImagesToPlot)

    val articleClassCount = articleClassLabels.size

    SwingUtilities.invokeLater { () =>
      val frame = new JFrame(s"Sample Images from Data Provider (Batch Size: $numImagesInBatch)")
      frame.setDefaultCloseOperation(javax.swing.WindowConstants.DISPOSE_ON_CLOSE)

      val panel = new JPanel(new GridLayout(1, displayImageCount, 5, 5))

      for (i <- 0 until displayImageCount) {
        val singleImageTensor = imagesTensor.select(1, i + 1)
        val bufferedImage = toBufferedImage(singleImageTensor)

        val singleLabelTensor = labelsTensor.select(1, i + 1)
        val labelArray = singleLabelTensor.toArray()

        val articleOneHotValues = labelArray.take(articleClassCount)
        val colorOneHotValues = labelArray.drop(articleClassCount)

        val articleClassIndex = articleOneHotValues.zipWithIndex.maxBy(_._1)._2
        val colorClassIndex = colorOneHotValues.zipWithIndex.maxBy(_._1)._2

        val articleLabel = articleClassLabels.getOrElse(articleClassIndex, s"Unknown Article ($articleClassIndex)")
        val colorLabel = colorClassLabels.getOrElse(colorClassIndex, s"Unknown Color ($colorClassIndex)")

        val imgLabel = new JLabel(new ImageIcon(bufferedImage))
        imgLabel.setText(s"<html><center>Type: ${articleLabel}<br>Color: ${colorLabel}</center></html>")
        imgLabel.setHorizontalTextPosition(SwingConstants.CENTER)
        imgLabel.setVerticalTextPosition(SwingConstants.BOTTOM)
        
        val imgPanel = new JPanel(new BorderLayout())
        imgPanel.add(imgLabel, BorderLayout.CENTER)
        panel.add(imgPanel)
      }

      frame.add(panel)
      frame.pack()
      frame.setLocationRelativeTo(null)
      frame.setVisible(true)
    }

    println(s"Images Tensor shape: ${imagesTensor.size().mkString("(", ",", ")")}")
    println(s"Labels Tensor shape: ${labelsTensor.size().mkString("(", ",", ")")}")
  }
}
