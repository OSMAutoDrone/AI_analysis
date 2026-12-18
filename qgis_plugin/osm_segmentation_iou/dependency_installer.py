"""Installs the missing Python packages from QGIS, so users never need the OSGeo4W Shell."""
import subprocess
import sys
import traceback

from qgis.core import Qgis, QgsMessageLog, QgsTask

from .core.dependencies import pip_install_args, qgis_python

LOG_TAG = "OSM Segmentation IoU"


class DependencyInstallTask(QgsTask):
    """Runs pip in the background; its output goes to the "OSM Segmentation IoU" log panel."""

    def __init__(self, packages, on_finished):
        """
        Args:
            packages: pip package names to install.
            on_finished: Called as on_finished(task) in the main thread; task.error is None on success.
        """
        super().__init__("Installing OSM Segmentation IoU dependencies", QgsTask.Flags())
        self.packages = packages
        self.on_finished = on_finished
        self.error = None

    def run(self):
        python = qgis_python()
        if python is None:
            self.error = f"QGIS's Python interpreter was not found in {sys.exec_prefix}."
            return False

        command = [python, *pip_install_args(self.packages)]
        QgsMessageLog.logMessage("Running: " + " ".join(command), LOG_TAG, Qgis.Info)
        # No console window popping up on Windows.
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            process = subprocess.run(command, capture_output=True, text=True, creationflags=flags)
        except OSError as e:
            self.error = str(e)
            return False

        QgsMessageLog.logMessage(process.stdout, LOG_TAG, Qgis.Info)
        if process.returncode != 0:
            QgsMessageLog.logMessage(process.stderr, LOG_TAG, Qgis.Critical)
            # The last lines of pip's output hold the actual reason (network, no wheel...).
            self.error = "\n".join(process.stderr.strip().splitlines()[-5:]) or f"pip exited with {process.returncode}"
            return False
        return True

    def finished(self, succeeded):
        # An exception escaping finished() (called by QGIS's C++ code) can crash QGIS.
        try:
            self.on_finished(self)
        except Exception:
            QgsMessageLog.logMessage(traceback.format_exc(), LOG_TAG, Qgis.Critical)
