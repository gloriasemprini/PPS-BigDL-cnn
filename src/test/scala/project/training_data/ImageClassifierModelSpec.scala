import com.intel.analytics.bigdl.dllib.nn.ClassNLLCriterion
import com.intel.analytics.bigdl.dllib.tensor.Tensor
import com.intel.analytics.bigdl.dllib.utils.RandomGenerator
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

final class ImageClassifierModelSpec extends AnyFunSuite with Matchers {

  test("rifiuta un numero di classi non positivo") {
    val invalidNumberOfClasses = 0
    val exception = intercept[IllegalArgumentException] {
      ImageClassifierModel(invalidNumberOfClasses)
    }

    exception.getMessage should include("numero di classi")
  }

  test("produce un output con una riga per immagine e una colonna per classe") {
    val batchSize = 2
    val numberOfClasses = 10
    val model = ImageClassifierModel(numberOfClasses)
    val input = Tensor[Float](Array(batchSize, 3, Constants.IMAGE_SIZE, Constants.IMAGE_SIZE)).rand()
    val output = model.forward(input).toTensor[Float]

    output.dim() shouldBe 2
    output.size(1) shouldBe batchSize
    output.size(2) shouldBe numberOfClasses
  }

  test("produce soltanto output finiti") {
    val model = ImageClassifierModel(Constants.NUM_CLASSES)
    val input = Tensor[Float](Array(1, 3, Constants.IMAGE_SIZE, Constants.IMAGE_SIZE)).rand()
    val output = model.forward(input).toTensor[Float]
    val values = output.storage().array()

    values.forall(value => !value.isNaN && !value.isInfinite) shouldBe true
  }

  test("completa forward, calcolo della loss e backward con valori finiti") {
    val batchSize = 2
    val model = ImageClassifierModel(Constants.NUM_CLASSES)
    val criterion = ClassNLLCriterion[Float]()
    val input = Tensor[Float](Array(batchSize, 3, Constants.IMAGE_SIZE, Constants.IMAGE_SIZE)).rand()
    val target = Tensor[Float](Array(1.0f, 2.0f), Array(batchSize))

    model.zeroGradParameters()
    val output = model.forward(input).toTensor[Float]
    val loss = criterion.forward(output, target)
    val lossGradient = criterion.backward(output, target)
    val inputGradient = model.backward(input, lossGradient).toTensor[Float]
    val parameterGradients = model.parameters()._2

    loss.isNaN shouldBe false
    loss.isInfinite shouldBe false
    inputGradient.size().toVector shouldBe input.size().toVector
    inputGradient.storage().array().forall(value => !value.isNaN && !value.isInfinite) shouldBe true
    parameterGradients should not be empty
    parameterGradients
      .flatMap(_.storage().array())
      .forall(value => !value.isNaN && !value.isInfinite) shouldBe true
  }

  test("riesce a fare overfitting su un dataset sintetico molto piccolo") {
    // Due immagini scure appartengono alla classe 1 e due chiare alla classe 2.
    RandomGenerator.RNG.setSeed(42L)
    val batchSize = 4
    val imageValues = 3 * Constants.IMAGE_SIZE * Constants.IMAGE_SIZE
    val darkImages = Array.fill(2 * imageValues)(-1.0f)
    val lightImages = Array.fill(2 * imageValues)(1.0f)
    val input = Tensor[Float](
      darkImages ++ lightImages,
      Array(batchSize, 3, Constants.IMAGE_SIZE, Constants.IMAGE_SIZE)
    )
    val target = Tensor[Float](Array(1.0f, 1.0f, 2.0f, 2.0f), Array(batchSize))
    val model = ImageClassifierModel(numClasses = 2)
    val criterion = ClassNLLCriterion[Float]()
    val learningRate = 0.02f

    def currentLoss(): Float = {
      val output = model.forward(input).toTensor[Float]
      criterion.forward(output, target)
    }

    val initialLoss = currentLoss()

    // Addestramento full-batch intenzionalmente minimo e deterministico.
    (1 to 20).foreach { _ =>
      model.zeroGradParameters()
      val output = model.forward(input).toTensor[Float]
      val lossGradient = criterion.backward(output, target)
      model.backward(input, lossGradient)

      val (parameters, gradients) = model.parameters()
      parameters.zip(gradients).foreach { case (parameter, gradient) =>
        parameter.add(-learningRate, gradient)
      }
    }

    val finalLoss = currentLoss()

    // Interessa la proprietà di apprendimento, non una loss esatta.
    finalLoss.isNaN shouldBe false
    finalLoss.isInfinite shouldBe false
    finalLoss should be < (initialLoss * 0.5f)
  }
}
