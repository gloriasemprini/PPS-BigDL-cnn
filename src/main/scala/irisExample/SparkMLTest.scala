package irisExample

import org.apache.spark.sql.SparkSession
import org.apache.spark.ml.feature.Tokenizer

object SparkMLTest {
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("Spark ML Test")
      .master("local[*]")
      .getOrCreate()

    import spark.implicits._

    val data = Seq((0, "Hello World"), (1, "Apache Spark ML"))
    val df = data.toDF("id", "text")

    val tokenizer = new Tokenizer().setInputCol("text").setOutputCol("words")
    val tokenized = tokenizer.transform(df)

    tokenized.show(false)
    
    spark.stop()
  }
}
