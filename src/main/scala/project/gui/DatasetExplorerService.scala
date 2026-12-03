import java.io.File
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths}

import scala.collection.JavaConverters._
import scala.collection.mutable.ArrayBuffer
import scala.util.Random

/** Dataset item - image and metadata of articles (bags, tshirts, etc.)
  * @param id Unique identifier of the article
  * @param articleType Type of the article (e.g., "Bags", "Tshirts")
  * @param baseColour Base colour of the article (e.g., "Red", "Blue")
  * @param gender Gender category of the article (e.g., "Men", "Women")
  * @param season Season category of the article (e.g., "Summer", "Winter")
  * @param year Year category of the article (e.g., "2021", "2022")
  * @param usage Usage category of the article (e.g., "Casual", "Formal")
  * @param displayName Display name of the article
  * @param imageFile File object representing the image file associated with the article
  */
case class DatasetItem(
    id: String,
    articleType: String,
    baseColour: String,
    gender: String,
    season: String,
    year: String,
    usage: String,
    displayName: String,
    imageFile: File
)

/** Dataset warning - issues during dataset loading (missing images, invalid CSV rows, etc.)
  * @param level The severity level of the warning
  * @param phase The phase of the dataset loading process where the warning occurred
  * @param category The category of the warning
  * @param resource The resource associated with the warning
  * @param message The message describing the warning
  */
case class DatasetWarning(
    level: String,
    phase: String,
    category: String,
    resource: String,
    message: String
)

/** Dataset summary - aggregated information about a specific article type
  * @param articleType The type of the article
  * @param total The total count of articles of this type
  * @param predominantColour The most common colour of articles of this type
  * @param colourDistribution A string representing the distribution of colours for articles of this type
  */
case class DatasetSummary(
    articleType: String,
    total: Int,
    predominantColour: String,
    colourDistribution: String
)

/** Dataset snapshot - collection of dataset items and warnings
  * @param items Vector of dataset items
  * @param warnings Vector of dataset warnings
  */
case class DatasetSnapshot(items: Vector[DatasetItem], warnings: Vector[DatasetWarning]) {
  val articleTypes: Vector[String] = items.map(_.articleType).distinct.sorted
  val colours: Vector[String] = items.map(_.baseColour).distinct.sorted
  /** Filter dataset items based on article type and colour.
    * @param articleType The article type to filter by
    * @param colour The colour to filter by
    * @return A vector of filtered dataset items
    */
  def filtered(articleType: Option[String], colour: Option[String]): Vector[DatasetItem] = {
    items.filter {
      item => articleType.forall(_ == item.articleType) && colour.forall(_ == item.baseColour)
    }
  }

  /** Summarize dataset by article type, including total count, predominant colour, and colour distribution.
    * @param articleType The article type to summarize
    * @param colour The colour to summarize
    * @return A vector of dataset summaries
    */
  def summaries(articleType: Option[String], colour: Option[String]): Vector[DatasetSummary] = {
    filtered(articleType, colour)
      .groupBy(_.articleType)
      .toVector
      .sortBy(_._1)
      .map { case (kind, rows) =>
        val coloursByCount = rows.groupBy(_.baseColour)
          .map {
            case (name, values) => name -> values.size
          }
          .toVector
          .sortBy {
            case (name, count) => (-count, name)
            }
        DatasetSummary(
          articleType = kind,
          total = rows.size,
          predominantColour = coloursByCount.headOption.map(_._1).getOrElse("-"),
          colourDistribution = coloursByCount.take(5).map { case (name, count) => s"$name: $count" }.mkString("  |  ")
        )
      }
  }

  /** Sample a specified number of dataset items
    * @param articleType The article type to sample
    * @param colour The colour to sample
    * @param requestedSize The number of items to sample
    * @return A vector of sampled dataset items
    */
  def sample(articleType: Option[String], colour: Option[String], requestedSize: Int): Vector[DatasetItem] = {
    val candidates = filtered(articleType, colour)
    val safeSize = math.max(1, requestedSize)

    if (articleType.isDefined) {
      Random.shuffle(candidates).take(safeSize).toVector
    } else {
      val groups = candidates.groupBy(_.articleType).toVector.sortBy(_._1)
      if (groups.isEmpty) Vector.empty
      else {
        val basePerGroup = math.max(1, safeSize / groups.size)
        val firstPass = for {
          (_, values) <- groups
          item <- Random.shuffle(values).take(basePerGroup)
        } yield item
        val remaining = candidates.filterNot(item => firstPass.exists(_.id == item.id))
        (firstPass ++ Random.shuffle(remaining).take(safeSize - firstPass.size)).take(safeSize).toVector
      }
    }
  }
}

/** Service for loading and processing the dataset */
object DatasetExplorerService {
  private val articleTypeMap = Map(
    "Heels" -> "Sandals",
    "Casual Shoes" -> "Shoes",
    "Sports Shoes" -> "Shoes"
  )
  private val colourMap = Map(
    "Lime Green" -> "Green",
    "Fluorescent Green" -> "Green",
    "Sea Green" -> "Green",
    "Teal" -> "Green",
    "Taupe" -> "White",
    "Grey Melange" -> "White",
    "Steel" -> "White",
    "Silver" -> "White",
    "Grey" -> "White",
    "Skin" -> "White",
    "Beige" -> "White",
    "Off White" -> "White",
    "Mushroom Brown" -> "Brown",
    "Nude" -> "Brown",
    "Coffee Brown" -> "Brown",
    "Burgundy" -> "Brown",
    "Copper" -> "Brown",
    "Bronze" -> "Brown",
    "Tan" -> "Brown",
    "Khaki" -> "Brown",
    "Rose" -> "Red",
    "Orange" -> "Red",
    "Rust" -> "Red",
    "Maroon" -> "Red",
    "Magenta" -> "Pink",
    "Peach" -> "Pink",
    "Mauve" -> "Purple",
    "Lavender" -> "Purple",
    "Metallic" -> "Black",
    "Charcoal" -> "Black",
    "Turquoise Blue" -> "Blue",
    "Mustard" -> "Yellow",
    "Gold" -> "Yellow",
    "Cream" -> "Multi",
    "Olive" -> "Multi",
    "Navy Blue" -> "Multi"
  )

  /**
   * Loads metadata and matches supported articles to their original image files.
   * @param csvPath The metadata CSV path.
   * @param imagesFolder The folder containing the original JPEG images.
   * @return The available articles and any warnings collected while loading.
   */
  def load(csvPath: String = DatasetPaths.RAW_DATA_PATH, imagesFolder: String = DatasetPaths.ORIGINAL_IMG_FOLDER): DatasetSnapshot = {
    DataExceptions.missingExplorerCsv(csvPath) match {
      case Some(warning) => return DatasetSnapshot(Vector.empty, Vector(warning))
      case None =>
    }

    val warnings = ArrayBuffer.empty[DatasetWarning]
    val items = ArrayBuffer.empty[DatasetItem]
    val csv = Paths.get(csvPath)

    val reader = Files.newBufferedReader(csv, StandardCharsets.UTF_8)
    try {
      val lines = reader.lines()
      try {
        lines.iterator().asScala.drop(1).zipWithIndex.foreach { case (line, zeroBasedIndex) =>
          val lineNumber = zeroBasedIndex + 2
          val columns = parseCsvLine(line)

          if (columns.length < 10) {
            warnings += DataExceptions.invalidExplorerRow(lineNumber, columns.length)
          } else {
            val id = columns(0).trim
            val articleType = articleTypeMap.getOrElse(columns(4).trim, columns(4).trim)
            val colour = colourMap.getOrElse(columns(5).trim, columns(5).trim)
            val image = Paths.get(imagesFolder, s"$id.jpg").toFile

            if (Constants.CLASSES.contains(articleType) && colour.nonEmpty) {
              if (image.isFile) {
                items += DatasetItem(
                  id = id,
                  articleType = articleType,
                  baseColour = colour,
                  gender = columns(1).trim,
                  season = columns(6).trim,
                  year = columns(7).trim,
                  usage = columns(8).trim,
                  displayName = columns.drop(9).mkString(",").trim,
                  imageFile = image
                )
              } else {
                warnings += DataExceptions.missingExplorerImage(id)
              }
            }
          }
        }
      } finally {
        lines.close()
      }
    } finally {
      reader.close()
    }
    DatasetSnapshot(items.toVector, warnings.toVector)
  }

  /**
   * Splits a CSV line into fields while handling quoted commas and escaped quotes.
   * @param line The CSV line to parse.
   * @return The fields in their original order.
   */
  private def parseCsvLine(line: String): Vector[String] = {
    val result = ArrayBuffer.empty[String]
    val current = new StringBuilder
    var insideQuotes = false
    var index = 0

    while (index < line.length) {
      line.charAt(index) match {
        case '"' if insideQuotes && index + 1 < line.length && line.charAt(index + 1) == '"' =>
          current.append('"')
          index += 1
        case '"' => insideQuotes = !insideQuotes
        case ',' if !insideQuotes =>
          result += current.toString()
          current.clear()
        case character => current.append(character)
      }
      index += 1
    }

    result += current.toString()
    result.toVector
  }
}
