package simpleNNexample

import com.intel.analytics.bigdl.dllib.nn._
import com.intel.analytics.bigdl.dllib.tensor.Tensor
import com.intel.analytics.bigdl.dllib.utils.Engine
import com.intel.analytics.bigdl.numeric.NumericFloat
import org.apache.spark.SparkContext

/** A simple example of a neural network using BigDL.
  * This example demonstrates how to create a simple feedforward neural network
  * with one hidden layer and train it on a small dataset.
  */
object SimpleNNExample {
  
  /**
    * The main entry point for the SimpleNNExample application.
    * @param args Command-line arguments (not used).
    */
  def main(args: Array[String]): Unit = {
    val conf = Engine.createSparkConf()
      .setAppName("SimpleNNExample")
      .setMaster("local[4]")

    val sc = new SparkContext(conf)
    Engine.init

    try {
      val model = Sequential[Float]()
        .add(Linear(4, 5))
        .add(ReLU())
        .add(Linear(5, 3))
        .add(SoftMax())

      val input = Tensor[Float](
        Array(0.2f, 0.4f, 0.6f, 0.8f),
        Array(1, 4)
      )

      val output = model.forward(input)

      println(s"Modello:\n$model")
      println(s"Input:\n$input")
      println(s"Output:\n$output")
    } finally {
      sc.stop()
    }
  }
}
