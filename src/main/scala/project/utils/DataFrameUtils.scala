import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._
import scala.util.Random

object DataFrameUtils {


/** Filters a DataFrame based on the value of a specific column.
   * @param df The DataFrame to filter.
   * @param columnName The name of the column to filter on.
   * @param value The value to match in the specified column.
   * @return A new filtered DataFrame.
   */
  def getDataFrameBy(df: DataFrame, columnName: String, value: String): DataFrame = {
    df.filter(col(columnName) === value)
  }

  /**
   * Filters a DataFrame based on the article type.
   * @param df The DataFrame to filter.
   * @param articleType The article type to match.
   * @return A new filtered DataFrame.
   */
  def getDataFrameByArticleType(df: DataFrame, articleType: String): DataFrame = {
    getDataFrameBy(df, "articleType", articleType)
  }

  /**
   * Filters a DataFrame based on the base color.
   * @param df The DataFrame to filter.
   * @param color The color to search for.
   * @return A new filtered DataFrame.
   */
  def getDataFrameByColor(df: DataFrame, color: String): DataFrame = {
    getDataFrameBy(df, "baseColour", color)
  }

  /**
   * Filters articles in a DataFrame based on a list of classes (article types).
   * @param df The DataFrame to filter.
   * @param classes A sequence of article types to include.
   * @return A new filtered DataFrame.
   */
  def filterArticles(df: DataFrame, classes: Seq[String]): DataFrame = {
    df.filter(col("articleType").isin(classes: _*))
  }

  /**
    * Filters articles and balances the number of elements per color.
    * @param df The DataFrame to filter.
    * @param classes A sequence of article types to include.
    * @param maxPerColor The maximum number of elements per color to sample.
    * @return A new filtered and balanced DataFrame.
    */
  def filterArticlesByColours(df: DataFrame, classes: Seq[String], maxPerColor: Int = 100): DataFrame = {
    val filteredDf = df.filter(col("articleType").isin(classes: _*))

    val sampledIdsPerColor = filteredDf
      .groupBy("baseColour")
      .agg(
        collect_list(col("id").cast("string")).as("ids_to_sample") 
      )
      .withColumn("sampled_ids_list",
        callUDF(
          "sampleList",
          col("ids_to_sample"),
          lit(maxPerColor),
          lit(System.nanoTime()) 
        )
      )
      .select(col("baseColour").as("sampled_baseColour"), explode(col("sampled_ids_list")).as("sampled_id")) 


    filteredDf.join(sampledIdsPerColor, 
                    (filteredDf("id") === sampledIdsPerColor("sampled_id")) && 
                    (filteredDf("baseColour") === sampledIdsPerColor("sampled_baseColour")),
                    "inner")
              .drop("sampled_id")
              .drop("sampled_baseColour")
  }

  /**
    * Prints the total count and base colors for each article type in the DataFrame.
    * @param df The DataFrame to analyze.
    */
  def printByArticleAndColorNoLimit(df: DataFrame): Unit = {
    val CLASSES = Seq("Watches", "Handbags", "Sunglasses", "Belts", "Flip Flops")

    println("\n--- Analysis: Total Count and Base Colors by Article Type ---")
    
    for (articleType <- CLASSES) {
      val filteredDf = DataFrameUtils.getDataFrameByArticleType(df, articleType)
      
      val totalCount = filteredDf.count()
      println(s"Total for '${articleType}': $totalCount")

      println(s"Base Colors for '${articleType}':")
      val baseColorCounts = filteredDf
        .groupBy("baseColour")
        .count()
        .orderBy(desc("count"))

      baseColorCounts.show(false)
      println("-" * 50)
    }
  }
}