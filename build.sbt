name := "PPS-PROJECT"

version := "0.1.0"

scalaVersion := "2.12.15"

val sparkVersion = "3.1.3"
val bigdlVersion = "2.4.0"
val dl4jVersion = "1.0.0-M2.1"
val loggingVersion = "2.17.2"
val javafxVersion = "16"

resolvers += "ossrh repository" at "https://oss.sonatype.org/content/repositories/snapshots/"

excludeDependencies += ExclusionRule(
  organization = "org.slf4j",
  name = "slf4j-log4j12"
)

libraryDependencies ++= Seq(
  "org.scalafx" %% "scalafx" % "16.0.0-R24",
  "org.openjfx" % "javafx-base" % javafxVersion classifier "win",
  "org.openjfx" % "javafx-controls" % javafxVersion classifier "win",
  "org.openjfx" % "javafx-graphics" % javafxVersion classifier "win",
  "org.openjfx" % "javafx-media" % javafxVersion classifier "win",
  "org.apache.logging.log4j" % "log4j-api" % loggingVersion,
  "org.apache.logging.log4j" % "log4j-core" % loggingVersion,
  "org.apache.spark" %% "spark-core" % sparkVersion,
  "org.apache.spark" %% "spark-sql" % sparkVersion,
  "org.apache.spark" %% "spark-mllib" % sparkVersion,
  "org.apache.spark" %% "spark-hive" % sparkVersion,
  "com.intel.analytics.bigdl.core.native.mkl" % "mkl-java-win64" % "0.10.0",
  "com.intel.analytics.bigdl.core.native.opencv" % "opencv-java-win64" % "0.10.0",
  "com.intel.analytics.bigdl" % "bigdl-dllib-spark_3.1.3" % bigdlVersion classifier "jar-with-dependencies",  //"org.deeplearning4j" % "deeplearning4j-core" % dl4jVersion,
  "org.tensorflow" % "tensorflow" % "1.15.0",
  "org.tensorflow" % "proto" % "1.15.0",
  "org.tensorflow" % "libtensorflow" % "1.15.0",
  "org.tensorflow" % "tensorflow-core-platform" % "1.1.0",
  "org.slf4j" % "slf4j-api" % "1.7.36",
  "org.apache.logging.log4j" % "log4j-slf4j-impl" % loggingVersion,
  "org.jfree" % "jfreechart" % "1.5.4",
  "org.jfree" % "jcommon" % "1.0.24",
  "org.scalatest" %% "scalatest" % "3.2.20" % Test
)

Compile / run / mainClass := Some("Main")

Compile / run / javaOptions += {
  val paths = Seq(
    sys.env.get("OPENCV_NATIVE_HOME"),
    sys.env.get("CUDA_PATH").map(_ + "\\bin"),
    sys.env.get("CUDA_PATH").map(_ + "\\lib\\x64"),
    sys.env.get("CUDNN_HOME").map(_ + "\\bin")
  ).flatten

  s"-Djava.library.path=${paths.mkString(java.io.File.pathSeparator)}"
}

run / javaOptions ++= Seq(
  "--add-opens=java.base/java.lang=ALL-UNNAMED",
  "--add-opens=java.base/java.lang=ALL-UNNAMED",
  "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED",
  "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED",
  "--add-opens=java.base/java.io=ALL-UNNAMED",
  "--add-opens=java.base/java.net=ALL-UNNAMED",
  "--add-opens=java.base/java.nio=ALL-UNNAMED",
  "--add-opens=java.base/java.nio.channels=ALL-UNNAMED",
  "--add-opens=java.base/java.util=ALL-UNNAMED",
  "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED",
  "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED",
  "--add-opens=java.base/jdk.internal.misc=ALL-UNNAMED",
  "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
  "--add-opens=java.base/sun.security.action=ALL-UNNAMED",
  "--add-opens=java.base/sun.util.calendar=ALL-UNNAMED",
  "-Dio.netty.tryReflectionSetAccessible=true",
  "-Dio.netty.noUnsafe=true",
  "-Dorg.bytedeco.javacpp.logger.debug=true",
  "-Dorg.bytedeco.javacpp.platform.debug=true",
  "-Dlog4j.configurationFile=file:src/main/resources/log4j2.xml"
)

run / fork := true
