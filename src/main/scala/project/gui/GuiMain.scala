import scalafx.application.JFXApp3
import scalafx.scene.Scene

object GuiMain extends JFXApp3 {
  private var mainWindow: Option[PpsMainWindow] = None

  override def start(): Unit = {
    val appWindow = new PpsMainWindow
    mainWindow = Some(appWindow)

    stage = new JFXApp3.PrimaryStage {
      title = "PPS - AI Dataset Studio"
      width = 1380
      height = 900
      minWidth = 1120
      minHeight = 740
      scene = new Scene {
        root = appWindow.root
        stylesheets.add(getClass.getResource("/pps-dark.css").toExternalForm)
      }
    }
  }

  override def stopApp(): Unit = mainWindow.foreach(_.shutdown())
}
