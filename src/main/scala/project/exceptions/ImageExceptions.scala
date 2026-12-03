import com.intel.analytics.bigdl.dllib.tensor.Tensor
import java.awt.image.BufferedImage
import java.io.File
import java.nio.file.{Files, Path, Paths, StandardCopyOption}
import java.util.Comparator
import javax.imageio.ImageIO
import org.apache.log4j.Logger
import org.opencv.core.Mat

object ImageExceptions {
  /**
   * Creates the specified directory if it does not already exist, and logs a message indicating that the directory was created.
   * @param directory The path to the directory to create.
   * @param createdMessage The message to log if the directory is created.
   */
  def createDirectoryIfMissing(directory: Path, createdMessage: String): Unit = {
    if (!Files.exists(directory)) {
      Files.createDirectories(directory)
      println(createdMessage)
    }
  }

  /**
   * Copies an image from the input path to the output path if the input file exists. Logs a warning if the input file is missing.
   * @param imageId The identifier of the image being copied.
   * @param inputPath The path to the source image file.
   * @param outputPath The path to the destination where the image should be copied.
   */
  def copyImageIfPresent(imageId: String, inputPath: Path, outputPath: Path): Unit = {
    if (Files.exists(inputPath)) {
      try {
        Files.copy(inputPath, outputPath, StandardCopyOption.REPLACE_EXISTING)
      } catch {
        case e: Exception => println(s"Error copying image $imageId: ${e.getMessage}")
      }
    } else {
      println(s"WARNING: Original image not found for ID: $imageId at $inputPath. Skipping copy.")
    }
  }

  /**
   * Checks if the provided sequence of image IDs is non-empty. Logs a message if it is empty.
   * @param imageIds A sequence of image IDs to check.
   * @param emptyMessage The message to log if the sequence is empty.
   * @return True if the sequence is non-empty, false otherwise.
   */
  def hasImageIds(imageIds: Seq[String], emptyMessage: String): Boolean = {
    val available = imageIds.nonEmpty
    if (!available) println(emptyMessage)
    available
  }

  /**
   * Handles the loading of an image file, executing the provided load operation if the file exists, or executing alternative operations if it does not.
   * @param imageId The identifier of the image being loaded.
   * @param imageFile The File object representing the image to load.
   * @param load The operation to execute if the image file exists.
   * @param onMissing The operation to execute if the image file is missing.
   * @param onError The operation to execute if an error occurs during loading, taking the error message as a parameter.
   */
  def handleImageLoading(imageId: String, imageFile: File)(load: => Unit)(
    onMissing: => Unit,
    onError: String => Unit
  ): Unit = {
    if (imageFile.exists()) {
      try {
        load
      } catch {
        case e: Exception =>
          onError(e.getMessage)
          println(s"Error loading image $imageId: ${e.getMessage}")
      }
    } else {
      onMissing
      println(s"WARNING: Image not found for ID: $imageId at ${imageFile.getPath}")
    }
  }

  /**
   * Checks if the number of channels in an image is supported (1 for grayscale or 3 for RGB). Logs a warning if it is not supported.
   * @param channels The number of channels in the image.
   * @param logger The logger to use for logging warnings.
   * @return True if the number of channels is supported, false otherwise.
   */
  def hasSupportedChannelCount(channels: Int, logger: Logger): Boolean = {
    val supported = channels == 1 || channels == 3
    if (!supported) {
      logger.warn(s"Unsupported number of channels: $channels. Only 1 (grayscale) or 3 (RGB) are supported. Creating blank image.")
    }
    supported
  }

  /**
   * Validates that the tensor dimensions for an image are either 3 or 4. Logs an error and throws an exception if the dimensions are unsupported.
   * @param dimensions The number of dimensions in the tensor.
   * @param logger The logger to use for logging errors.
   * @throws IllegalArgumentException if the tensor dimensions are not supported.
   */
  def requireSupportedTensorDimensions(dimensions: Int, logger: Logger): Unit = {
    if (dimensions != 3 && dimensions != 4) {
      logger.error(s"Unexpected tensor dimension for image: $dimensions. Expected 3 or 4.")
      throw new IllegalArgumentException(s"Unsupported tensor dimensions: $dimensions. Expected 3 or 4 for images.")
    }
  }

  /**
    * Checks if the provided iterator of batches has any elements. Logs a message if it is empty.
    * @param batches The iterator of batches to check.
    * @param sourceName The name of the source for logging purposes.
    * @return True if the iterator has elements, false otherwise.
    */
  def hasImageBatch(batches: Iterator[_], sourceName: String): Boolean = {
    val available = batches.hasNext
    if (!available) println(s"No data available from the $sourceName.")
    available
  }

  /**
    * Validates that the provided OpenCV Mat image is not empty. Throws an exception if it is empty.
    * @param image The OpenCV Mat image to validate.
    * @throws IllegalArgumentException if the image is empty.
    */
  def requireDecodedImage(image: Mat): Unit = {
    if (image.empty()) {
      throw new IllegalArgumentException("Failed to decode image bytes into OpenCV Mat.")
    }
  }

  /**
    * Checks if the provided image paths string is non-empty. Logs a message if it is empty.
    * @param imagePaths The string containing image paths to check.
    * @param folder The folder being checked for images.
    * @param reportProgress A function to report progress messages.
    * @return True if the image paths string is non-empty, false otherwise.
    */
  def hasImagePaths(imagePaths: String, folder: String, reportProgress: (String, Boolean) => Unit): Boolean = {
    if (imagePaths.isEmpty) {
      println(s"No image files found in $folder. Skipping BigDL preprocessing and returning empty DataFrame.")
      reportProgress("No images found in the input folder.", true)
      false
    } else {
      true
    }
  }

  /**
    * Checks if the provided tensor is usable (non-null, non-empty, and has at least 2 dimensions).
    * @param tensor The tensor to check.
    * @return True if the tensor is usable, false otherwise.
    */
  def hasUsableTensor(tensor: Tensor[Float]): Boolean =
    tensor != null && !tensor.isEmpty && tensor.nDimension() >= 2

  /**
    * Checks if the provided image dimensions are positive.
    * @param channels The number of channels in the image.
    * @param height The height of the image.
    * @param width The width of the image.
    * @return True if all dimensions are positive, false otherwise.
    */
  def hasPositiveDimensions(channels: Int, height: Int, width: Int): Boolean =
    channels > 0 && height > 0 && width > 0

  /**
    * Checks if the provided image shape is valid by ensuring positive dimensions and matching element count.
    * @param channels The number of channels in the image.
    * @param height The height of the image.
    * @param width The width of the image.
    * @param elementCount The total number of elements in the image tensor.
    * @return True if the shape is valid, false otherwise.
    */
  def hasValidShape(channels: Int, height: Int, width: Int, elementCount: Long): Boolean =
    hasPositiveDimensions(channels, height, width) && channels.toLong * height * width == elementCount

  /**
    * Logs a warning message indicating that an image was skipped due to an invalid tensor or unsupported dimensions during saving.
    * @param uri The URI of the image that was skipped.
    */
  def warnInvalidTensor(uri: String): Unit =
    System.err.println(s"Skipping image $uri due to null/empty tensor or unsupported dimensions during saving.")

  /**
    * Logs a warning when the image dimensions or tensor element count are invalid.
    * @param uri The URI of the image that was skipped.
    * @param channels The number of image channels.
    * @param height The image height.
    * @param width The image width.
    * @param actualElements The number of elements in the tensor.
    */
  def warnInvalidShape(uri: String, channels: Int, height: Int, width: Int, actualElements: Long): Unit = {
    val expectedElements = channels.toLong * height * width
    System.err.println(
      s"Skipping image $uri due to invalid dimensions or data length mismatch during saving. " +
        s"Dimensions: ${channels}x${height}x${width}, " +
        s"expected elements: $expectedElements, actual elements: $actualElements."
    )
  }

  /**
    * Reports a warning if any invalid images were skipped.
    * @param count The number of skipped images.
    * @param reportProgress The callback that receives the message and warning flag.
    */
  def reportSkippedImages(count: Long, reportProgress: (String, Boolean) => Unit): Unit = {
    if (count > 0) {
      reportProgress(s"$count invalid images were skipped; see the warnings for details.", true)
    }
  }

  /**
    * Logs a message if preprocessing produced no valid image metadata.
    * @param isEmpty Whether the collection of valid metadata is empty.
    * @return True if valid metadata is available, false otherwise.
    */
  def hasValidMetadata(isEmpty: Boolean): Boolean = {
    if (isEmpty) {
      println("No valid images found after BigDL preprocessing. Returning empty metadata DataFrame.")
    }
    !isEmpty
  }

  /**
    * Checks whether the training set directory exists and logs a warning if the check fails.
    * @param directory The training set directory to check.
    * @return True if the path exists and is a directory, false otherwise.
    */
  def isTrainingSetDirectory(directory: File): Boolean = {
    val valid = directory.exists() && directory.isDirectory
    if (!valid) {
      println(s"Warning: Training set folder does not exist or is not a directory: $directory. Returning 0.")
    }
    valid
  }

  /**
    * Checks whether additional images are needed for the given article type.
    * @param imagesNeeded The requested number of additional images.
    * @param articleType The article type used in the log message.
    * @return True if the requested count is positive, false otherwise.
    */
  def needsAugmentation(imagesNeeded: Int, articleType: String): Boolean = {
    if (imagesNeeded <= 0) {
      println(s"Nessuna augmentation necessaria per $articleType.")
      false
    } else {
      true
    }
  }

  /**
    * Logs a warning if no original images are available for augmentation.
    * @param originalCount The number of original images.
    * @param articleType The article type used in the warning.
    * @return True if the count is nonzero, false otherwise.
    */
  def hasOriginalImages(originalCount: Long, articleType: String): Boolean = {
    if (originalCount == 0) {
      println(s"Attenzione: Nessuna immagine originale disponibile per l'augmentation per $articleType. Saltando.")
      false
    } else {
      true
    }
  }

  /**
    * Reads the source image and logs a message if the file is missing or its format cannot be decoded.
    * @param sourcePath The path to the original image file.
    * @return The decoded image if available, or None.
    * @throws java.io.IOException if an I/O error occurs while reading the image.
    */
  def readOriginalImage(sourcePath: Path): Option[BufferedImage] = {
    if (!Files.isRegularFile(sourcePath)) {
      println(s"Avviso: File immagine originale non trovato: $sourcePath. Saltando.")
      return None
    }

    val image = Option(ImageIO.read(sourcePath.toFile))
    if (image.isEmpty) {
      println(s"Errore: Impossibile leggere l'immagine $sourcePath. Saltando.")
    }
    image
  }

  /**
    * Runs an augmentation operation and logs any exception so processing can continue.
    * @tparam A The type of result returned by the operation.
    * @param sourcePath The source image path used in the error message.
    * @param operation The augmentation operation to execute.
    * @return The operation result, or None if it throws an exception.
    */
  def skipOnFailure[A](sourcePath: Path)(operation: => Option[A]): Option[A] = {
    try {
      operation
    } catch {
      case exception: Exception =>
        println(s"Errore durante l'augmentation di $sourcePath: ${exception.getMessage}")
        None
    }
  }

  /**
    * Reports whether augmentation generated images for the given article type.
    * @param generatedCount The number of generated images.
    * @param articleType The article type used in the log message.
    * @return True if at least one image was generated, false otherwise.
    */
  def hasGeneratedImages(generatedCount: Long, articleType: String): Boolean = {
    if (generatedCount > 0) {
      println(s"Aggiunte $generatedCount nuove righe al DataFrame per l'augmentation di $articleType.")
      true
    } else {
      println(s"Nessuna immagine aumentata generata per $articleType.")
      false
    }
  }

  /**
    * Checks whether the augmentation source path exists and logs an error if it is missing.
    * @param folder The path to the augmentation source folder.
    * @return True if the path exists, false otherwise.
    */
  def hasAugmentationSource(folder: String): Boolean = {
    val exists = Files.exists(Paths.get(folder))
    if (!exists) {
      println(s"ERRORE: La cartella sorgente per l'augmentation ($folder) non esiste.")
    }
    exists
  }

  /**
    * Removes the existing output directory and its contents before creating it again.
    * Logs individual deletion failures and continues with the remaining paths.
    * @param folder The output directory to recreate.
    * @param cleaningMessage The message to log before cleaning an existing directory.
    */
  def recreateOutputDirectory(folder: Path, cleaningMessage: String): Unit = {
    if (Files.exists(folder)) {
      println(cleaningMessage)
      val paths = Files.walk(folder)
      try {
        paths.sorted(Comparator.reverseOrder[Path]()).forEach { path =>
          try {
            Files.delete(path)
          } catch {
            case e: Exception =>
              println(s"Errore durante l'eliminazione del file ${path.getFileName}: ${e.getMessage}")
          }
        }
      } finally {
        paths.close()
      }
    }
    Files.createDirectories(folder)
  }

  /**
    * Checks whether the source image path exists and logs a message if it is missing.
    * @param sourceFile The source image file to check.
    * @param missingMessage The message to log if the path is missing.
    * @return True if the path exists, false otherwise.
    */
  def hasSourceImage(sourceFile: File, missingMessage: => String): Boolean = {
    val exists = sourceFile.exists()
    if (!exists) {
      println(missingMessage)
    }
    exists
  }

  /**
    * Copies an image, replacing any existing destination file, and logs copy failures.
    * @param sourceFile The image file to copy.
    * @param destination The destination image path.
    * @param errorMessage The message prefix to log if the copy fails.
    */
  def copyImage(sourceFile: File, destination: Path, errorMessage: => String): Unit = {
    try {
      Files.copy(sourceFile.toPath, destination, StandardCopyOption.REPLACE_EXISTING)
    } catch {
      case e: Exception =>
        println(s"$errorMessage: ${e.getMessage}")
    }
  }
}
