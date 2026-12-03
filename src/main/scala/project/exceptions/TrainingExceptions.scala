object TrainingExceptions {
  /** Validates the provided pipeline configuration parameters and throws an exception if any validation fails.
    * @param batchSize The size of each batch during training.
    * @param epochs The number of epochs for training.
    * @param optimizerStrategy The strategy used for optimization.
    * @param optimizerSettings The settings for the optimizer.
    * @throws IllegalArgumentException if any validation fails.
    */
  def requireValidPipelineConfig(batchSize: Int, epochs: Int, optimizerStrategy: OptimizerStrategy, optimizerSettings: OptimizerSettings): Unit = {
    require(batchSize > 0, "The batch size must be greater than zero")
    val workerThreads = ParallelismSettings.localWorkerThreads
    require(batchSize % workerThreads == 0, s"The batch size must be a multiple of $workerThreads")
    require(epochs > 0, "The number of epochs must be greater than zero")
    require(optimizerStrategy != null, "An optimizer must be selected")
    require(optimizerSettings != null, "The optimizer configuration cannot be empty")
    optimizerStrategy.requireValid(optimizerSettings)
  }

  /**
    * Throws an exception if the provided errors vector is not empty, indicating invalid optimizer configuration.
    * @param errors A vector of error messages to check.
    * @throws IllegalArgumentException if the errors vector is not empty.
    */
  def requireNoOptimizerErrors(errors: Vector[String]): Unit =
    require(errors.isEmpty, errors.mkString("Configurazione optimizer non valida: ", "; ", ""))

  /**
    * Validates common optimizer settings and returns a vector of error messages if any validation fails.
    * @param settings The optimizer settings to validate.
    * @return A vector of error messages, empty if no errors are found.
    */
  def commonErrors(settings: OptimizerSettings): Vector[String] = Vector(
    errorWhen(!isPositiveFinite(settings.learningRate), "Il learning rate deve essere finito e maggiore di zero"),
    errorWhen(!isNonNegativeFinite(settings.learningRateDecay), "Il learning-rate decay deve essere finito e non negativo"),
    errorWhen(!isNonNegativeFinite(settings.weightDecay), "Il weight decay deve essere finito e non negativo")
  ).flatten

  /**
    * Validates the specific settings for the SGD optimizer strategy and returns a vector of error messages if any validation fails.
    * @param settings The optimizer settings to validate.
    * @return A vector of error messages, empty if no errors are found.
    */
  def sgdErrors(settings: OptimizerSettings): Vector[String] = Vector(
    errorWhen(!isNonNegativeFinite(settings.momentum), "Il momentum deve essere finito e non negativo"),
    errorWhen(!isNonNegativeFinite(settings.dampening), "Il dampening deve essere finito e non negativo"),
    errorWhen(settings.nesterov && settings.momentum <= 0.0, "Nesterov richiede un momentum maggiore di zero"),
    errorWhen(settings.nesterov && settings.dampening != 0.0, "Nesterov richiede dampening uguale a zero")
  ).flatten

  /**
    * Validates the specific settings for the Adam optimizer strategy and returns a vector of error messages if any validation fails.
    * @param settings The optimizer settings to validate.
    * @return A vector of error messages, empty if no errors are found.
    */
  def adamErrors(settings: OptimizerSettings): Vector[String] = Vector(
    errorWhen(settings.beta1 < 0.0 || settings.beta1 >= 1.0 || settings.beta1.isNaN, "Beta1 deve essere compreso tra 0 incluso e 1 escluso"),
    errorWhen(settings.beta2 < 0.0 || settings.beta2 >= 1.0 || settings.beta2.isNaN, "Beta2 deve essere compreso tra 0 incluso e 1 escluso"),
    errorWhen(!isPositiveFinite(settings.epsilon), "Epsilon deve essere finito e maggiore di zero")
  ).flatten

  /**
    * Checks if a given value is positive and finite.
    * @param value The value to check.
    * @return True if the value is positive and finite, false otherwise.
    */
  private def isPositiveFinite(value: Double): Boolean =
    !value.isNaN && !value.isInfinity && value > 0.0

  /**
    * Checks if a given value is non-negative and finite.
    * @param value The value to check.
    * @return True if the value is non-negative and finite, false otherwise.
    */
  private def isNonNegativeFinite(value: Double): Boolean =
    !value.isNaN && !value.isInfinity && value >= 0.0

  /**
    * Returns an Option containing the provided message if the condition is true, or None if the condition is false.
    * @param condition The condition to evaluate.
    * @param message The error message to return if the condition is true.
    * @return Some(message) if the condition is true, None otherwise.
    */
  private def errorWhen(condition: Boolean, message: String): Option[String] =
    if (condition) Some(message) else None

  /**
   * Throws an IllegalArgumentException if the number of classes is not positive.
   *
   * @param numClasses The number of classes to validate.
   */
  def requirePositiveClassCount(numClasses: Int): Unit =
    require(numClasses > 0, "Il numero di classi deve essere maggiore di zero")
}
