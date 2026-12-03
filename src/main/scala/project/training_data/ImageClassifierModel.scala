import com.intel.analytics.bigdl.dllib.nn.{Sequential, SpatialConvolution, ReLU, SpatialMaxPooling, Reshape, Linear, LogSoftMax}
import com.intel.analytics.bigdl.dllib.nn.abstractnn.AbstractModule
import com.intel.analytics.bigdl.dllib.tensor.Tensor
import com.intel.analytics.bigdl.dllib.utils.Shape

object ImageClassifierModel {
  /**
   * Create a simple CNN model for image classification.
   * @param numClasses The number of output classes for classification.
   * @return A Sequential model representing the CNN architecture.
   */
  def apply(numClasses: Int): com.intel.analytics.bigdl.Module[Float] = {
    TrainingExceptions.requirePositiveClassCount(numClasses)
    Sequential[Float]()
      .add(SpatialConvolution(3, 6, 5, 5))
      .add(ReLU())
      .add(SpatialMaxPooling(2, 2, 2, 2))
      .add(SpatialConvolution(6, 16, 5, 5))
      .add(ReLU())
      .add(SpatialMaxPooling(2, 2, 2, 2))
      .add(Reshape(Array(16 * 17 * 17)))
      .add(Linear(16 * 17 * 17, 120))
      .add(ReLU())
      .add(Linear(120, 84))
      .add(ReLU())
      .add(Linear(84, numClasses))
      .add(LogSoftMax())
  }
}
