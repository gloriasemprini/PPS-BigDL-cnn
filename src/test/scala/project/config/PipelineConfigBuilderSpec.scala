import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

final class PipelineConfigBuilderSpec extends AnyFunSuite with Matchers {

  test("costruisce una configurazione valida") {
    val validBatchSize = ParallelismSettings.localWorkerThreads * 2
    val optimizerSettings = OptimizerSettings(learningRate = 0.001)

    val config = PipelineConfigBuilder()
      .withBatchSize(validBatchSize)
      .withEpochs(3)
      .withOptimizer(OptimizerStrategies.AdamStrategy)
      .withOptimizerSettings(optimizerSettings)
      .build()

    config.batchSize shouldBe validBatchSize
    config.epochs shouldBe 3
    config.optimizerStrategy shouldBe OptimizerStrategies.AdamStrategy
    config.optimizerSettings shouldBe optimizerSettings
  }

  test("rifiuta un batch size non divisibile per il numero di worker locali") {
    val workers = ParallelismSettings.localWorkerThreads

    if (workers > 1) {
      val invalidBatchSize = workers + 1
      val exception = intercept[IllegalArgumentException] {
        PipelineConfigBuilder()
          .withBatchSize(invalidBatchSize)
          .build()
      }

      exception.getMessage should include(s"multiplo di $workers")
    } else {
      succeed
    }
  }

  test("rifiuta un numero di epoche non positivo") {
    val builder = PipelineConfigBuilder().withEpochs(0)
    val exception = intercept[IllegalArgumentException] {
      builder.build()
    }

    exception.getMessage should include("Il numero di epoche deve essere maggiore di zero")
  }

  test("propaga la validazione della configurazione dell'optimizer") {
    val builder = PipelineConfigBuilder()
      .withOptimizer(OptimizerStrategies.AdamStrategy)
      .withOptimizerSettings(OptimizerSettings(learningRate = 0.0))

    val exception = intercept[IllegalArgumentException] {
      builder.build()
    }
    
    exception.getMessage should include("Configurazione optimizer non valida")
    exception.getMessage should include("learning rate")
  }
}
