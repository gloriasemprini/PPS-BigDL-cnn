/**
 * Utility object for managing parallelism settings in the application.
 */
object ParallelismSettings {
  val availableProcessors: Int = Runtime.getRuntime.availableProcessors()
  val localWorkerThreads: Int = math.max(1, availableProcessors - 1)
  val sparkMaster: String = s"local[$localWorkerThreads]"

  /**
   * Validates and returns a suitable batch size based on the requested batch size and the number of local worker threads.
   * @param requestedBatchSize The desired batch size.
   * @return A valid batch size that is a multiple of the number of local worker threads.
   */
  def validBatchSize(requestedBatchSize: Int): Int = {
    require(requestedBatchSize > 0, "The batch size must be greater than zero")
    val multiplier = math.ceil(requestedBatchSize.toDouble / localWorkerThreads.toDouble).toInt
    math.max(1, multiplier) * localWorkerThreads
  }

  /**
   * Generates a vector of valid batch sizes that are multiples of the number of local worker threads, up to a specified maximum.
   * @param maxBatchSize The maximum batch size to consider (default is 512).
   * @return A vector of valid batch sizes.
   */
  def validBatchSizes(maxBatchSize: Int = 512): Vector[Int] = {
    val maximumMultiplier = math.max(1, maxBatchSize / localWorkerThreads)
    (1 to maximumMultiplier).map(_ * localWorkerThreads).toVector
  }
}
