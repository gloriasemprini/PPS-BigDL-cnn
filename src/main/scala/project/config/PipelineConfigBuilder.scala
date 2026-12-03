/**
 * Represents the configuration for a machine learning pipeline.
 *
 * @param batchSize The size of each batch during training.
 * @param epochs The number of epochs for training.
 * @param optimizerStrategy The strategy used for optimization.
 * @param optimizerSettings The settings for the optimizer.
 */
final case class PipelineConfig(
    batchSize: Int,
    epochs: Int,
    optimizerStrategy: OptimizerStrategy,
    optimizerSettings: OptimizerSettings
)

/**
 * Builder for creating instances of PipelineConfig with a fluent API.
 *
 * @param batchSize The size of each batch during training.
 * @param epochs The number of epochs for training.
 * @param optimizerStrategy The strategy used for optimization.
 * @param optimizerSettings The settings for the optimizer.
 */
final case class PipelineConfigBuilder private (
    private val batchSize: Int,
    private val epochs: Int,
    private val optimizerStrategy: OptimizerStrategy,
    private val optimizerSettings: OptimizerSettings
) {

  /**
   * Sets the batch size for the pipeline configuration.
   * @param value The batch size to set.
   * @return A new instance of PipelineConfigBuilder with the updated batch size.
   */
  def withBatchSize(value: Int): PipelineConfigBuilder = copy(batchSize = value)
  /**
   * Sets the number of epochs for the pipeline configuration.
   * @param value The number of epochs to set.
   * @return A new instance of PipelineConfigBuilder with the updated number of epochs.
   */
  def withEpochs(value: Int): PipelineConfigBuilder = copy(epochs = value)
  /**
   * Sets the optimizer strategy for the pipeline configuration.
   * @param value The optimizer strategy to set.
   * @return A new instance of PipelineConfigBuilder with the updated optimizer strategy.
   */
  def withOptimizer(value: OptimizerStrategy): PipelineConfigBuilder = copy(optimizerStrategy = value)
  /**
   * Sets the optimizer settings for the pipeline configuration.
   * @param value The optimizer settings to set.
   * @return A new instance of PipelineConfigBuilder with the updated optimizer settings.
   */
  def withOptimizerSettings(value: OptimizerSettings): PipelineConfigBuilder = copy(optimizerSettings = value)
  /**
   * Sets the learning rate for the pipeline configuration.
   * @param value The learning rate to set.
   * @return A new instance of PipelineConfigBuilder with the updated learning rate.
   */
  def withLearningRate(value: Double): PipelineConfigBuilder =
    copy(optimizerSettings = optimizerSettings.copy(learningRate = value))

  /**
   * Builds the PipelineConfig instance after validating the provided parameters.
   * @return A valid instance of PipelineConfig.
   * @throws IllegalArgumentException if any validation fails.
   */
  def build(): PipelineConfig = {
    TrainingExceptions.requireValidPipelineConfig(batchSize, epochs, optimizerStrategy, optimizerSettings)

    PipelineConfig(batchSize, epochs, optimizerStrategy, optimizerSettings)
  }
}

/**
 * Companion object for PipelineConfigBuilder providing a default instance.
 */
object PipelineConfigBuilder {
  /**
   * Creates a new instance of PipelineConfigBuilder with default values.
   * @return A new instance of PipelineConfigBuilder.
   */
  def apply(): PipelineConfigBuilder = new PipelineConfigBuilder(
    batchSize = ParallelismSettings.validBatchSize(Constants.BATCH_SIZE),
    epochs = Constants.NUM_EPOCHS,
    optimizerStrategy = OptimizerStrategies.default,
    optimizerSettings = OptimizerSettings()
  )
}
