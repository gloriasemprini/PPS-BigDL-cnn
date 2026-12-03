import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._

object DataframeLoader {

  /** 
   * Loads the DataFrame from the CSV file, ensuring that the file exists and filtering out rows with null 'baseColour'.
   * @param spark The current SparkSession.
   * @return The loaded and cleaned DataFrame.
   */
  def loadDf(spark: SparkSession): DataFrame = {
    val csvFilePath = DatasetPaths.RAW_DATA_PATH
    DataExceptions.requireCsvExists(csvFilePath, spark)

    val df = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv(csvFilePath)

    val cleanedDf = df.filter(col("baseColour").isNotNull)

    cleanedDf
  }

  /**
   * Aggregates the 'baseColour' column in the DataFrame according to a predefined mapping.
   * @param df The input DataFrame.
   * @return The DataFrame with aggregated 'baseColour' values.
   */
  def aggregateColours(df: DataFrame): DataFrame = {
    val baseColourCol = "baseColour"

    val colorMap = Map(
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

    val mapColorFunc = (color: String) => colorMap.getOrElse(color, color)
    val mapColorUDF = udf(mapColorFunc)

    df.withColumn(baseColourCol, mapColorUDF(col(baseColourCol)))
      .withColumn(baseColourCol, trim(col(baseColourCol)))
      .withColumn(baseColourCol, initcap(col(baseColourCol)))
  }

  /**
   * Aggregates the 'articleType' column in the DataFrame according to a predefined mapping.
   * @param df The input DataFrame.
   * @return The DataFrame with aggregated 'articleType' values.
   */
  def aggregateArticleTypes(df: DataFrame): DataFrame = {
    val articleTypeCol = "articleType"

    val typeMap = Map(
      "Heels" -> "Sandals",
      "Casual Shoes" -> "Shoes",
      "Sports Shoes" -> "Shoes"
    )

    val mapTypeFunc = (articleType: String) => typeMap.getOrElse(articleType, articleType)
    val mapTypeUDF = udf(mapTypeFunc)

    df.withColumn(articleTypeCol, mapTypeUDF(col(articleTypeCol)))
      .withColumn(articleTypeCol, trim(col(articleTypeCol)))
      .withColumn(articleTypeCol, initcap(col(articleTypeCol)))
  }

  /**
   * Loads the DataFrame, filters out rows with blacklisted IDs, and aggregates 'baseColour' and 'articleType'.
   * @param spark The current SparkSession.
   * @return The cleaned and processed DataFrame.
   */
  def getCleanDF(spark: SparkSession): DataFrame = {
    var df = loadDf(spark)

    val blackList = Seq(35467, 36105, 24501, 24502, 24504, 5623, 10804, 12529, 17028, 17029,17736, 23826, 24768, 35575, 35632, 39954,
      47084, 5851, 5852, 12348, 37408,37409, 37410, 39374, 39375, 39376,39377, 44998, 45017, 48014, 48015, 50400,
      50401, 50402, 58446, 59282, 34774,34777, 51301, 47145,47146,34776,34781,47147,58157, 34773, 34888,34779,34780,
      34782,47138,47140,47142,47144, 51271, 51272, 1790, 6125, 8217, 9573, 9911, 6896, 1535, 1566, 1577, 1581, 4451,
      55004, 19222, 49690, 49699, 12345, 23558, 23559, 23593, 26735, 26781, 26785, 32528, 32531, 32549, 32550, 41904,
      43098, 43099, 43100, 44949, 45719, 45720, 45721, 52871, 31847, 36802, 51519, 51522, 51523, 51524, 54651, 54652,
      56342, 32530, 5364, 5365, 4363, 5582, 5593, 24459, 5381, 5380, 5402,
      7217).map(_.toString) ++ (37876 to 37896).map(_.toString) ++ (21571 to 21575).map(_.toString) ++ (46896 to 46901).map(_.toString)

    df = df.filter(!col("id").isin(blackList: _*))
    df = aggregateColours(df)
    df = aggregateArticleTypes(df)
    
    df
  }
}
