import com.intel.analytics.bigdl.dllib.optim.{Adam, SGD}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

final class OptimizerStrategySpec extends AnyFunSuite with Matchers {

  test("Adam accetta una configurazione valida e costruisce l'optimizer atteso") {
    val settings = OptimizerSettings(
      learningRate = 0.001,
      beta1 = 0.9,
      beta2 = 0.999,
      epsilon = 1e-8
    )

    val errors = OptimizerStrategies.AdamStrategy.validationErrors(settings)
    val optimizer = OptimizerStrategies.AdamStrategy.create(settings)

    errors shouldBe empty
    optimizer shouldBe a[Adam[_]]
  }

  test("SGD accetta una configurazione valida e costruisce l'optimizer atteso") {
    val settings = OptimizerSettings(
      learningRate = 0.01,
      momentum = 0.9,
      dampening = 0.0,
      nesterov = true
    )

    val errors = OptimizerStrategies.SGDStrategy.validationErrors(settings)
    val optimizer = OptimizerStrategies.SGDStrategy.create(settings)

    errors shouldBe empty
    optimizer shouldBe a[SGD[_]]
  }

  test("ogni optimizer rifiuta un learning rate non positivo, NaN o infinito") {
    val invalidLearningRates = Seq(0.0, -0.001, Double.NaN, Double.PositiveInfinity)

    invalidLearningRates.foreach { learningRate =>
      val errors = OptimizerStrategies.AdamStrategy.validationErrors(
        OptimizerSettings(learningRate = learningRate)
      )

      errors should contain("Il learning rate deve essere finito e maggiore di zero")
    }
  }

  test("Adam richiede beta1 e beta2 nell'intervallo da zero incluso a uno escluso") {
    val invalidSettings = Seq(
      OptimizerSettings(beta1 = -0.1),
      OptimizerSettings(beta1 = 1.0),
      OptimizerSettings(beta1 = Double.NaN),
      OptimizerSettings(beta2 = -0.1),
      OptimizerSettings(beta2 = 1.0),
      OptimizerSettings(beta2 = Double.NaN)
    )

    invalidSettings.foreach { settings =>
      OptimizerStrategies.AdamStrategy.validationErrors(settings) should not be empty
    }
  }

  test("Adam richiede epsilon finito e maggiore di zero") {
    val invalidEpsilons = Seq(0.0, -1e-8, Double.NaN, Double.PositiveInfinity)

    invalidEpsilons.foreach { epsilon =>
      val errors = OptimizerStrategies.AdamStrategy.validationErrors(
        OptimizerSettings(epsilon = epsilon)
      )

      errors should contain("Epsilon deve essere finito e maggiore di zero")
    }
  }

  test("SGD rifiuta momentum e dampening negativi o non finiti") {
    val invalidSettings = Seq(
      OptimizerSettings(momentum = -0.1),
      OptimizerSettings(momentum = Double.NaN),
      OptimizerSettings(momentum = Double.PositiveInfinity),
      OptimizerSettings(dampening = -0.1),
      OptimizerSettings(dampening = Double.NaN),
      OptimizerSettings(dampening = Double.PositiveInfinity)
    )

    invalidSettings.foreach { settings =>
      OptimizerStrategies.SGDStrategy.validationErrors(settings) should not be empty
    }
  }

  test("SGD con Nesterov richiede momentum positivo") {
    val settings = OptimizerSettings(momentum = 0.0, dampening = 0.0, nesterov = true)
    val errors = OptimizerStrategies.SGDStrategy.validationErrors(settings)

    errors should contain("Nesterov richiede un momentum maggiore di zero")
  }

  test("SGD con Nesterov richiede dampening uguale a zero") {
    val settings = OptimizerSettings(momentum = 0.9, dampening = 0.1, nesterov = true)
    val errors = OptimizerStrategies.SGDStrategy.validationErrors(settings)

    errors should contain("Nesterov richiede dampening uguale a zero")
  }

  test("create impedisce la costruzione di un optimizer con configurazione non valida") {
    val settings = OptimizerSettings(learningRate = 0.0)
    val exception = intercept[IllegalArgumentException] {
      OptimizerStrategies.AdamStrategy.create(settings)
    }

    exception.getMessage should include("Configurazione optimizer non valida")
  }

  test("fromId riconosce gli optimizer ignorando spazi e differenze tra maiuscole e minuscole") {
    val adamId = "  AdAm  "
    val sgdId = "sGd"
    val adam = OptimizerStrategies.fromId(adamId)
    val sgd = OptimizerStrategies.fromId(sgdId)
    val unknown = OptimizerStrategies.fromId("rmsprop")

    adam should contain(OptimizerStrategies.AdamStrategy)
    sgd should contain(OptimizerStrategies.SGDStrategy)
    unknown shouldBe None
  }

  test("la strategia predefinita è SGD ed entrambe le strategie sono selezionabili") {
    val strategies = OptimizerStrategies.all

    OptimizerStrategies.default shouldBe OptimizerStrategies.SGDStrategy
    strategies should contain allOf (
      OptimizerStrategies.SGDStrategy,
      OptimizerStrategies.AdamStrategy
    )
  }
}
