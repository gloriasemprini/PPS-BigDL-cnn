import com.intel.analytics.bigdl.dllib.optim.{Adam, OptimMethod, SGD}
import com.intel.analytics.bigdl.numeric.NumericFloat
/**
 * Shared parameters for optimizer strategies. Each strategy uses only the relevant ones.
 * @param learningRate The learning rate for the optimizer.
 * @param learningRateDecay The decay rate for the learning rate.
 * @param weightDecay The weight decay (L2 regularization) for the optimizer.
 * @param momentum The momentum factor for SGD optimizer.
 * @param dampening The dampening factor for SGD optimizer.
 * @param nesterov Whether to use Nesterov momentum for SGD optimizer.
 * @param beta1 The exponential decay rate for the first moment estimates in Adam optimizer.
 * @param beta2 The exponential decay rate for the second moment estimates in Adam optimizer.
 * @param epsilon A small constant for numerical stability in Adam optimizer.
 */
final case class OptimizerSettings(
    learningRate: Double = 0.001,
    learningRateDecay: Double = 0.0,
    weightDecay: Double = 0.0,
    momentum: Double = 0.9,
    dampening: Double = 0.0,
    nesterov: Boolean = false,
    beta1: Double = 0.9,
    beta2: Double = 0.999,
    epsilon: Double = 1e-8
)

/**
 * Trait representing an optimizer strategy. Each strategy has a unique ID, display name, and description.
 * It provides methods for validating settings, creating optimizers, and building specific optimizers.
 */
sealed trait OptimizerStrategy {
  def id: String
  def displayName: String
  def description: String

/** Validates the provided optimizer settings and returns a vector of error messages.
   * @param settings The optimizer settings to validate.
   * @return A vector of error messages, empty if no errors are found.
   */
  final def validationErrors(settings: OptimizerSettings): Vector[String] =
    TrainingExceptions.commonErrors(settings) ++ validateSpecific(settings)

/** Validates the provided optimizer settings and throws an exception if any errors are found.
   * @param settings The optimizer settings to validate.
   * @throws IllegalArgumentException if any validation errors are found.
   */
  final def requireValid(settings: OptimizerSettings): Unit =
    TrainingExceptions.requireNoOptimizerErrors(validationErrors(settings))

  /** Creates an optimizer based on the provided settings. Validates the settings before creation.
   * @param settings The optimizer settings to use for creating the optimizer.
   * @return An instance of OptimMethod[Float] based on the provided settings.
   * @throws IllegalArgumentException if any validation errors are found.
   */
  final def create(settings: OptimizerSettings): OptimMethod[Float] = {
    requireValid(settings)
    build(settings)
  }

  /** Builds the specific optimizer based on the provided settings. This method is implemented by each specific strategy.
   * @param settings The optimizer settings to use for building the optimizer.
   * @return An instance of OptimMethod[Float] based on the provided settings.
   */
  protected def build(settings: OptimizerSettings): OptimMethod[Float]

  /** Validates the specific settings for the optimizer strategy. This method is implemented by each specific strategy.
   * @param settings The optimizer settings to validate.
   * @return A vector of error messages, empty if no errors are found.
   */
  protected def validateSpecific(settings: OptimizerSettings): Vector[String]

  /** Returns a string representation of the optimizer strategy, which is its display name.
   * @return The display name of the optimizer strategy.
   */
  override final def toString: String = displayName
}

/**
 * Object containing all available optimizer strategies and utility methods for accessing them.
 */
object OptimizerStrategies {
  /** Stochastic Gradient Descent (SGD) strategy with optional momentum. */
  case object SGDStrategy extends OptimizerStrategy {
    override val id: String = "sgd"
    override val displayName: String = "SGD"
    override val description: String = "Discesa del gradiente stocastica con momentum opzionale"

    /** Validates the specific settings for the SGD optimizer strategy.
      * @param settings The optimizer settings to validate.
      * @return A vector of error messages, empty if no errors are found.
      */
    override protected def validateSpecific(settings: OptimizerSettings): Vector[String] =
      TrainingExceptions.sgdErrors(settings)

    /** Builds the SGD optimizer based on the provided settings.
      * @param settings The optimizer settings to use for building the optimizer.
      * @return An instance of SGD[Float] based on the provided settings.
      */
    override protected def build(settings: OptimizerSettings): OptimMethod[Float] =
      new SGD[Float](
        learningRate = settings.learningRate,
        learningRateDecay = settings.learningRateDecay,
        weightDecay = settings.weightDecay,
        momentum = settings.momentum,
        dampening = settings.dampening,
        nesterov = settings.nesterov
      )
  }

  /** Adam optimizer strategy. */
  case object AdamStrategy extends OptimizerStrategy {
    override val id: String = "adam"
    override val displayName: String = "Adam"
    override val description: String = "Ottimizzazione adattiva basata sui momenti del gradiente"

    /** Validates the specific settings for the Adam optimizer strategy.
      * @param settings The optimizer settings to validate.
      * @return A vector of error messages, empty if no errors are found.
      */
    override protected def validateSpecific(settings: OptimizerSettings): Vector[String] =
      TrainingExceptions.adamErrors(settings)

    /** Builds the Adam optimizer based on the provided settings.
      * @param settings The optimizer settings to use for building the optimizer.
      * @return An instance of Adam[Float] based on the provided settings.
      */
    override protected def build(settings: OptimizerSettings): OptimMethod[Float] =
      new Adam[Float](
        learningRate = settings.learningRate,
        learningRateDecay = settings.learningRateDecay,
        beta1 = settings.beta1,
        beta2 = settings.beta2,
        Epsilon = settings.epsilon
      )
  }

  val all: Vector[OptimizerStrategy] = Vector(SGDStrategy, AdamStrategy)
  val default: OptimizerStrategy = SGDStrategy

  /** Finds an optimizer strategy by its ID, ignoring case and trimming whitespace.
    * @param id The ID of the optimizer strategy to find.
    * @return An Option containing the found OptimizerStrategy, or None if not found.
    */
  def fromId(id: String): Option[OptimizerStrategy] =
    all.find(_.id.equalsIgnoreCase(id.trim))
}
