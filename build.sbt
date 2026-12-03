name := "PPS-PROJECT"

version := "0.1.0"

scalaVersion := "2.12.15"

val sparkVersion = "3.1.3"
val bigdlVersion = "2.4.0"
val dl4jVersion = "1.0.0-M2.1"
val loggingVersion = "2.17.2"
val javafxVersion = "16"

resolvers += "ossrh repository" at "https://oss.sonatype.org/content/repositories/snapshots/"

// Spark 3.1 porta transitivamente il vecchio binding Log4j 1.x.
// Il progetto usa Log4j 2 tramite log4j-slf4j-impl, quindi lo escludiamo
// per evitare che SLF4J trovi due implementazioni contemporaneamente.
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
  //"org.datavec" % "datavec-api" % dl4jVersion,
  //"org.datavec" % "datavec-data-image" % dl4jVersion,
  //"org.bytedeco" % "opencv-platform" % "4.10.0-1.5.11",
  //"org.bytedeco" % "javacpp" % "1.5.11",
  "org.tensorflow" % "tensorflow" % "1.15.0", // Artefatto principale per TF 1.x Java API
  "org.tensorflow" % "proto" % "1.15.0",    // CRUCIALE per org.tensorflow.util.Event
  "org.tensorflow" % "libtensorflow" % "1.15.0", // Librerie native per Windows
  "org.tensorflow" % "tensorflow-core-platform" % "1.1.0",
  //"org.nd4j" % "nd4j-cuda-11.6" % dl4jVersion,
  //"org.nd4j" % "nd4j-native" % dl4jVersion,
  "org.slf4j" % "slf4j-api" % "1.7.36",
  "org.apache.logging.log4j" % "log4j-slf4j-impl" % loggingVersion,
  "org.jfree" % "jfreechart" % "1.5.4",
  "org.jfree" % "jcommon" % "1.0.24",
  "org.scalatest" %% "scalatest" % "3.2.20" % Test
)

// Assicurati che questa parte sia presente e punti alla tua classe principale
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
  //"-Dorg.bytedeco.javacpp.platform=windows-x86_64",
  //raw"""-Djava.library.path=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.6\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.6\lib\x64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.6\extras\CUPTI\lib64;C:\Program Files\NVIDIA\CUDNN\v9.4\bin;C:\Users\andre\native_libs""",
  //raw"""-Djava.library.path=C:\Users\Glo\native_libs""",
  "-Dorg.bytedeco.javacpp.logger.debug=true",
  "-Dorg.bytedeco.javacpp.platform.debug=true",
  "-Dlog4j.configurationFile=file:src/main/resources/log4j2.xml"
)

run / fork := true
