"""GUI setup and launcher for TraceISO."""

from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import List

from tools.qt_runtime import configure_qt_runtime

configure_qt_runtime()

from PyQt5 import QtCore, QtGui, QtWidgets


APP_ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS_FILE = APP_ROOT / "requirements.txt"
VENV_DIR = APP_ROOT / "venv"
SNAPSHOT_FILE = VENV_DIR / ".requirements.snapshot"

# Packages the runtime repair force-reinstalls (SetupWorker.run). The install
# prompt names them, so keep the two in step.
REPAIR_PACKAGES = ("numpy", "scipy", "pandas<3", "h5py", "pyarrow")

INSTALL_BUSY_MESSAGE = "Installation in progress. Wait for it to finish before closing."
INSTALL_REFUSED_MESSAGE = "Stop TraceISO before installing packages into its environment."
SETUP_FAILED_STATUS = "Status: setup failed — see the Setup Log."
# Upper bound on the package import check. A cold first import of the
# scientific stack can take tens of seconds; a hung import must not leave
# the launcher refusing Close and Install for ever.
RUNTIME_HEALTH_TIMEOUT_S = 120
CHECK_BUSY_CLOSE_MESSAGE = (
    "Checking the installation. Close again when the check has finished (at most 2 minutes)."
)
CHECK_BUSY_INSTALL_MESSAGE = "Checking the installation. Try again when the check has finished."
LAUNCH_DURING_INSTALL_MESSAGE = "Installation in progress. Launch TraceISO when it has finished."
# UI/UX small defects H4 and H5.
# Limit for the last-resort "cmd /c start" browser request.
BROWSER_START_TIMEOUT_S = 10
BROWSER_OPEN_FAILED_STATUS = "TraceISO is running, but the browser did not open. Use Open in Browser."
TRACEISO_STOPPED_STATUS = "Status: TraceISO stopped."
LAUNCHER_SUBTITLE = "Starts TraceISO in your browser. Keep this window open while you use it."

# UI/UX plan 2 LA1 (OD12 wording). The check confirms that requirements.txt
# matches what setup last installed and that the core packages import; it
# does not show that the packages are the newest, or that a server runs.
READY_STATUS = "Status: installation checked. Ready to start TraceISO."
STARTING_STATUS = "Status: starting TraceISO…"
RUNNING_STATUS = "Status: TraceISO is running."
# Statuses that claim a TraceISO server this window started; replaced by
# TRACEISO_STOPPED_STATUS when that server ends.
_TRACEISO_LIVE_STATUSES = (STARTING_STATUS, RUNNING_STATUS, BROWSER_OPEN_FAILED_STATUS)
_STATUS_COLOURS = {"neutral": "#7a7269", "ok": "#15803d", "warn": "#c2410c"}

# UI/UX plan 2 LA2: the install button is named from the last check.
INSTALL_LABEL = "Install"
INSTALL_UPDATES_LABEL = "Install updates"
REPAIR_LABEL = "Repair environment"
INSTALL_TOOLTIPS = {
    INSTALL_LABEL: "Setup has not completed in this folder. Installs the packages in requirements.txt.",
    INSTALL_UPDATES_LABEL: (
        "requirements.txt differs from what setup last installed. "
        "Installs the packages it now lists."
    ),
    REPAIR_LABEL: (
        "The installation matches requirements.txt. Reinstalls its packages "
        "(and the scientific packages if the import check failed)."
    ),
}


def install_button_label(*, environment_installed: bool, requirements_changed: bool) -> str:
    """Name the install button after what the last check found.

    ``environment_installed`` means setup completed here at least once (the
    venv interpreter and the requirements snapshot that setup writes last both
    exist). Requirements that match lead to "Repair environment" whether the
    import check passed or failed: either way the button re-runs the install.
    """
    if not environment_installed:
        return INSTALL_LABEL
    if requirements_changed:
        return INSTALL_UPDATES_LABEL
    return REPAIR_LABEL


def exit_alert(title: str, code, was_ready: bool, log_path) -> tuple:
    """Title and text of the alert when a tool this window started exits.

    A tool that never became ready failed to launch. One that had started and
    then exited with an error code stopped; calling that "Launch Failed"
    misread a successful start (owner's manual check 3.2, plan 2 follow-up).
    """
    if was_ready:
        return f"{title} stopped", f"{title} stopped with exit code {code}.\nLog: {log_path}"
    return "Launch Failed", f"{title} exited ({code}).\nLog: {log_path}"


def _environment_installed() -> bool:
    return (VENV_DIR / "Scripts" / "python.exe").exists() and SNAPSHOT_FILE.exists()


def install_prompt_text(repair_runtime: bool) -> str:
    """The install confirmation: the steps SetupWorker will actually run."""
    steps = ["Update pip."]
    if repair_runtime:
        names = [name.split("<")[0] for name in REPAIR_PACKAGES]
        steps.append(
            "Reinstall " + ", ".join(names[:-1]) + " and " + names[-1]
            + " (runtime repair; downloads them again)."
        )
    steps += [
        "Install the packages in requirements.txt.",
        "Check that the installed packages are compatible.",
    ]
    lines = "\n".join(f"{n}. {step}" for n, step in enumerate(steps, start=1))
    return (
        "This changes the Python environment in the venv folder:\n\n"
        f"{lines}\n\nContinue?"
    )


def close_prompt_text(titles: List[str]) -> str:
    return (
        f"Closing stops: {', '.join(titles)}. "
        "Keep this window open while using TraceISO."
    )

_STYLE_SHEET = """
QWidget {
    background-color: #f8f6f1;
    color: #1a1715;
    font-family: "Segoe UI", "Helvetica Neue", "DejaVu Sans", sans-serif;
    font-size: 13px;
}

QGroupBox {
    border: 1px solid #e6dfd2;
    border-radius: 4px;
    margin-top: 10px;
    padding-top: 14px;
    font-weight: 600;
    color: #4a443e;
    background-color: #ffffff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 4px;
    color: #7a7269;
}

QPlainTextEdit {
    background-color: #ffffff;
    border: 1px solid #e6dfd2;
    border-radius: 4px;
    padding: 6px;
    font-family: "Consolas", "Menlo", "DejaVu Sans Mono", monospace;
    font-size: 12px;
}

QPushButton {
    background-color: #ffffff;
    color: #1a1715;
    border: 1px solid #e6dfd2;
    border-radius: 4px;
    padding: 6px 14px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #f1ede4;
    border-color: #d4cab8;
}
QPushButton:pressed {
    background-color: #e6dfd2;
}
QPushButton:disabled {
    background-color: #f8f6f1;
    color: #a89f93;
    border-color: #e6dfd2;
}
QPushButton[class="primary"] {
    background-color: #1a1715;
    color: #ffffff;
    border-color: #1a1715;
}
QPushButton[class="primary"]:hover {
    background-color: #4a443e;
}
QPushButton[class="primary"]:disabled {
    background-color: #a89f93;
    color: #f8f6f1;
    border-color: #a89f93;
}
"""


def _venv_python() -> Path:
    candidate = VENV_DIR / "Scripts" / "python.exe"
    if candidate.exists():
        return candidate
    return Path(sys.executable)


def _requirements_changed() -> bool:
    if not REQUIREMENTS_FILE.exists():
        return True
    if not SNAPSHOT_FILE.exists():
        return True
    requirements = REQUIREMENTS_FILE.read_text(encoding="utf-8").splitlines()
    snapshot = SNAPSHOT_FILE.read_text(encoding="utf-8").splitlines()
    return requirements != snapshot


def _runtime_health_error() -> str | None:
    """Return None if core runtime imports work, else a short error string."""
    python_exe = _venv_python()
    if not python_exe.exists():
        return "Virtual environment python executable was not found."

    health_script = (
        "import importlib; "
        "mods=['numpy','pandas','scipy','h5py','pyarrow','streamlit']; "
        "[importlib.import_module(m) for m in mods]; "
        "import numpy._core._multiarray_umath as _m; "
        "print('ok')"
    )
    try:
        # On timeout, run() kills the child before raising.
        proc = subprocess.run(
            [str(python_exe), "-c", health_script],
            cwd=str(APP_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=RUNTIME_HEALTH_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return (
            f"Package import check did not finish within {RUNTIME_HEALTH_TIMEOUT_S} s "
            "and was stopped."
        )
    except OSError as exc:
        return f"Package import check could not start: {exc}"
    if proc.returncode == 0:
        return None

    output = (proc.stdout or "").strip()
    if len(output) > 1200:
        output = output[:1200] + "\n... (truncated)"
    return output or "Unknown runtime import error."


_PORT_HOST = "127.0.0.1"  # the --server.address the launcher passes to Streamlit
_PORT_CONNECT_TIMEOUT_S = 5.0
_OS_PORT_ATTEMPTS = 5
NO_FREE_PORT_MESSAGE = (
    "No free network port was found for TraceISO (tried {start}-{end} and ports offered by the "
    "operating system). Close other TraceISO or Streamlit windows and try again."
)


def _port_is_free(port: int) -> bool:
    """True only if a plain bind on the launcher's address succeeds and a connect is refused.

    No SO_REUSEADDR: on Windows it lets the probe bind beside a socket already
    listening on the port. A plain bind on 127.0.0.1 still succeeds beside a
    listener on 0.0.0.0 (for example a TraceISO started from a terminal), and
    Streamlit would then shadow that session for 127.0.0.1 traffic, so a
    connect must also be refused. A timeout or any other connect error counts
    as in use. On Windows a refused localhost connect takes about 2 s (SYN
    retries); only the port finally chosen pays that, because taken ports are
    rejected by the bind or by an accepted connect.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((_PORT_HOST, port))
        except OSError:
            return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(_PORT_CONNECT_TIMEOUT_S)
        try:
            probe.connect(("127.0.0.1", port))
        except ConnectionRefusedError:
            return True
        except OSError:
            return False
    return False


def _find_free_port(start: int = 8501, end: int = 8510) -> int:
    """First port in start..end that passes _port_is_free, else one from the OS that passes it.

    The range comes first so URLs stay familiar. Raises RuntimeError rather than
    returning a port that failed the check. A short race remains: another
    process can take the port between this probe and Streamlit's bind. If
    Streamlit then cannot bind, the launcher's readiness poll reports the
    failed start; the token in the URL path keeps any other server from
    answering the launcher's health check as if it were this launch.
    """
    for port in range(start, end + 1):
        if _port_is_free(port):
            return port
    for _ in range(_OS_PORT_ATTEMPTS):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((_PORT_HOST, 0))
            port = sock.getsockname()[1]
        if _port_is_free(port):
            return port
    raise RuntimeError(NO_FREE_PORT_MESSAGE.format(start=start, end=end))


class SetupWorker(QtCore.QThread):
    log_line = QtCore.pyqtSignal(str)
    done = QtCore.pyqtSignal(bool, str)

    def __init__(self, *, preview_only: bool = False, repair_runtime: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.preview_only = preview_only
        self.repair_runtime = repair_runtime
        self.python_exe = _venv_python()

    def _run_cmd(self, cmd: List[str]) -> int:
        self.log_line.emit(f"> {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            cwd=str(APP_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            self.log_line.emit(line.rstrip())
        return proc.wait()

    def run(self) -> None:
        if not REQUIREMENTS_FILE.exists():
            self.done.emit(False, "requirements.txt was not found.")
            return

        try:
            if self.preview_only:
                code = self._run_cmd(
                    [str(self.python_exe), "-m", "pip", "install", "--dry-run", "-r", str(REQUIREMENTS_FILE)]
                )
                if code != 0:
                    self.done.emit(False, "Dry-run preview failed.")
                    return
                self.done.emit(True, "Dry-run preview completed.")
                return

            code = self._run_cmd([str(self.python_exe), "-m", "pip", "install", "--upgrade", "pip"])
            if code != 0:
                self.done.emit(False, "Failed to upgrade pip.")
                return

            if self.repair_runtime:
                self.log_line.emit("[Setup] Runtime health check failed. Repairing scientific stack...")
                code = self._run_cmd(
                    [
                        str(self.python_exe),
                        "-m",
                        "pip",
                        "install",
                        "--upgrade",
                        "--force-reinstall",
                        "--no-cache-dir",
                        "--only-binary=:all:",
                        *REPAIR_PACKAGES,
                    ]
                )
                if code != 0:
                    self.done.emit(False, "Runtime repair install failed.")
                    return

            code = self._run_cmd([str(self.python_exe), "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)])
            if code != 0:
                self.done.emit(False, "Dependency installation failed.")
                return

            code = self._run_cmd([str(self.python_exe), "-m", "pip", "check"])
            if code != 0:
                self.done.emit(False, "Dependency compatibility check failed.")
                return

            runtime_error = _runtime_health_error()
            if runtime_error is not None:
                self.done.emit(False, f"Runtime validation failed after install:\n{runtime_error}")
                return

            SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REQUIREMENTS_FILE, SNAPSHOT_FILE)
            self.done.emit(True, "Dependencies installed/updated successfully.")
        except Exception as exc:  # pragma: no cover - defensive UI path
            self.done.emit(False, f"Unexpected error: {exc}")


class RuntimeHealthWorker(QtCore.QThread):
    done = QtCore.pyqtSignal(object)

    def run(self) -> None:
        # Always emit done: if the check raised, the window would never get a
        # result and Launch would stay disabled with no explanation.
        try:
            error = _runtime_health_error()
        except Exception as exc:  # pragma: no cover - defensive
            error = f"Package import check failed: {exc}"
        self.done.emit(error)


class LauncherWindow(QtWidgets.QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.worker: SetupWorker | None = None
        self.runtime_worker: RuntimeHealthWorker | None = None
        self.python_exe = _venv_python()
        self._autolaunch_attempted = False
        self._last_url: str | None = None
        self._runtime_error: str | None = None
        self._can_launch = False
        # LA1: the TraceISO lifecycle status to restore after a re-check, or
        # None when this window has no TraceISO starting or running.
        self._traceiso_status: str | None = None
        self._build_ui()
        self._refresh_state()
        QtCore.QTimer.singleShot(0, self._start_runtime_health_check)

    def _build_ui(self) -> None:
        self.setStyleSheet(_STYLE_SHEET)
        self.setWindowTitle("TraceISO Setup + Launcher")
        self.resize(860, 620)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        title = QtWidgets.QLabel("TraceISO Setup + Launcher")
        title.setStyleSheet("font-size: 22px; font-weight: 600; color: #1a1715; background: transparent;")
        layout.addWidget(title)

        # The launcher installs nothing on first run; 01_TraceISO_Launcher.bat
        # sends an incomplete setup to 00_Setup_Update_Dependencies.bat (H5).
        subtitle = QtWidgets.QLabel(LAUNCHER_SUBTITLE)
        subtitle.setStyleSheet("color: #7a7269; background: transparent;")
        layout.addWidget(subtitle)

        self.status_label = QtWidgets.QLabel("")
        layout.addWidget(self.status_label)

        req_group = QtWidgets.QGroupBox("Packages from requirements.txt")
        req_layout = QtWidgets.QVBoxLayout(req_group)
        self.requirements_view = QtWidgets.QPlainTextEdit()
        self.requirements_view.setReadOnly(True)
        req_layout.addWidget(self.requirements_view)
        layout.addWidget(req_group, 2)

        log_group = QtWidgets.QGroupBox("Setup Log")
        log_layout = QtWidgets.QVBoxLayout(log_group)
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        log_layout.addWidget(self.log_view)
        layout.addWidget(log_group, 3)

        btn_row = QtWidgets.QHBoxLayout()
        self.preview_btn = QtWidgets.QPushButton("Preview requirements")
        self.install_btn = QtWidgets.QPushButton(INSTALL_LABEL)
        self.install_btn.setProperty("class", "primary")
        self.launch_btn = QtWidgets.QPushButton("Launch TraceISO")
        self.launch_btn.setProperty("class", "primary")
        self.open_browser_btn = QtWidgets.QPushButton("Open in Browser")
        self.open_browser_btn.setEnabled(False)
        self.global_uc_btn = QtWidgets.QPushButton("Global UC Values")
        self.close_btn = QtWidgets.QPushButton("Close")
        btn_row.addWidget(self.preview_btn)
        btn_row.addWidget(self.install_btn)
        btn_row.addWidget(self.launch_btn)
        btn_row.addWidget(self.open_browser_btn)
        btn_row.addWidget(self.global_uc_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.close_btn)
        layout.addLayout(btn_row)

        self.preview_btn.clicked.connect(self._preview_install_plan)
        self.install_btn.clicked.connect(self._install_or_update)
        self.launch_btn.clicked.connect(self._launch_traceiso)
        self.open_browser_btn.clicked.connect(self._open_last_url)
        self.global_uc_btn.clicked.connect(self._launch_global_uncertainty_manager)
        self.close_btn.clicked.connect(self.close)

    def _refresh_state(self) -> None:
        if REQUIREMENTS_FILE.exists():
            self.requirements_view.setPlainText(REQUIREMENTS_FILE.read_text(encoding="utf-8", errors="replace"))
        else:
            self.requirements_view.setPlainText("requirements.txt not found.")

        requirements_changed = _requirements_changed()
        label = install_button_label(
            environment_installed=_environment_installed(),
            requirements_changed=requirements_changed,
        )
        self.install_btn.setText(label)
        self.install_btn.setToolTip(INSTALL_TOOLTIPS[label])
        self._can_launch = False
        if requirements_changed:
            self.status_label.setText("Status: setup required (dependencies not synced).")
            self.status_label.setStyleSheet("color: #c2410c; font-weight: 600; font-size: 14px; background: transparent;")
            self.launch_btn.setEnabled(False)
        else:
            self.status_label.setText("Status: checking runtime...")
            self.status_label.setStyleSheet("color: #7a7269; font-weight: 600; font-size: 14px; background: transparent;")
            self.launch_btn.setEnabled(False)
        
        # Force re-evaluation of QSS for buttons since their properties or states changed
        self.install_btn.style().unpolish(self.install_btn)
        self.install_btn.style().polish(self.install_btn)
        self.launch_btn.style().unpolish(self.launch_btn)
        self.launch_btn.style().polish(self.launch_btn)

    def _install_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _check_running(self) -> bool:
        return self.runtime_worker is not None and self.runtime_worker.isRunning()

    def _start_runtime_health_check(self) -> None:
        if _requirements_changed():
            return
        if self._check_running():
            return
        self.runtime_worker = RuntimeHealthWorker(self)
        self.runtime_worker.done.connect(self._on_runtime_health_done)
        # Install waits for the check: a check finishing during an install
        # would re-enable Launch and could auto-launch TraceISO from the venv
        # pip is changing.
        self.install_btn.setEnabled(False)
        self.runtime_worker.start()

    def _on_runtime_health_done(self, error: object) -> None:
        self._runtime_error = error if isinstance(error, str) else None
        self._can_launch = self._runtime_error is None and not _requirements_changed()
        if self._runtime_error:
            self._append_log(f"[Check] {self._runtime_error}")
            self.status_label.setText("Status: runtime repair required (package import check failed).")
            self.status_label.setStyleSheet("color: #c2410c; font-weight: 600; font-size: 14px; background: transparent;")
        elif self._traceiso_status is not None:
            # A re-check (after a preview) must not say "Ready to start" over
            # a TraceISO this window is already running.
            self._set_status(self._traceiso_status, "warn" if self._traceiso_status == BROWSER_OPEN_FAILED_STATUS else "ok")
        else:
            self._set_status(READY_STATUS, "ok")
        busy = self._install_running()
        self.launch_btn.setEnabled(self._can_launch and not busy)
        self.install_btn.setEnabled(not busy)
        QtCore.QTimer.singleShot(0, self._auto_launch_if_ready)

    def _auto_launch_if_ready(self) -> None:
        if self._autolaunch_attempted:
            return
        self._autolaunch_attempted = True
        # Never start TraceISO while packages are being installed.
        if self._can_launch and not self._install_running():
            self._launch_traceiso(auto=True)

    def _set_status(self, text: str, tone: str) -> None:
        self.status_label.setText(text)
        self.status_label.setStyleSheet(
            f"color: {_STATUS_COLOURS[tone]}; font-weight: 600; font-size: 14px; background: transparent;"
        )

    def _set_traceiso_status(self, text: str, tone: str = "neutral") -> None:
        """Show a TraceISO lifecycle status and remember it for re-checks."""
        self._traceiso_status = text
        self._set_status(text, tone)

    def _traceiso_ended(self) -> None:
        """The TraceISO server this window started has exited or timed out.

        It no longer runs (or never became ready), so a status that says it is
        starting or running is replaced. Any other status (a check in
        progress, a setup failure) is left as it is.
        """
        self._traceiso_status = None
        if self.status_label.text() in _TRACEISO_LIVE_STATUSES:
            self._set_status(TRACEISO_STOPPED_STATUS, "neutral")

    def _set_busy(self, busy: bool) -> None:
        self.preview_btn.setEnabled(not busy)
        self.install_btn.setEnabled(not busy and not self._check_running())
        self.launch_btn.setEnabled(not busy and self._can_launch)
        self.close_btn.setEnabled(not busy)

    def _append_log(self, text: str) -> None:
        self.log_view.appendPlainText(text)
        self.log_view.verticalScrollBar().setValue(self.log_view.verticalScrollBar().maximum())

    def _open_url(self, url: str) -> bool:
        """Ask the system to open *url*; False when no way of asking worked.

        True means the request was accepted, not that a browser window is
        known to be showing the page. Never raises: it runs in a timer slot.
        """
        try:
            if QtGui.QDesktopServices.openUrl(QtCore.QUrl(url)):
                return True
        except Exception:
            pass
        try:
            if webbrowser.open(url, new=2):
                return True
        except Exception:
            pass
        if sys.platform != "win32":
            return False
        # Last resort. Starting cmd.exe is not success: "start" sets a
        # non-zero exit code when Windows cannot hand the URL to a program.
        try:
            proc = subprocess.run(
                ["cmd", "/c", "start", "", url],
                cwd=str(APP_ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=BROWSER_START_TIMEOUT_S,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return proc.returncode == 0

    def _open_last_url(self) -> None:
        if not self._last_url:
            return
        if not self._open_url(self._last_url):
            QtWidgets.QMessageBox.warning(self, "Open Browser Failed", f"Could not open:\n{self._last_url}")

    def _launch_global_uncertainty_manager(self) -> None:
        try:
            self._start_owned_launch(
                [str(self.python_exe), "-m", "tools.global_uncertainty_manager"],
                title="Global Uncertainty Manager",
            )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self,
                "Launch Failed",
                f"Could not launch Global Uncertainty Values Manager:\n{exc}",
            )

    def _start_worker(self, *, preview_only: bool, repair_runtime: bool = False) -> None:
        if self.worker is not None and self.worker.isRunning():
            return

        self.worker = SetupWorker(preview_only=preview_only, repair_runtime=repair_runtime, parent=self)
        self.worker.log_line.connect(self._append_log)
        self.worker.done.connect(self._on_worker_done)
        self._set_busy(True)
        self.worker.start()

    def _preview_install_plan(self) -> None:
        self._append_log("")
        self._append_log("[Setup] Running pip dry-run preview...")
        self._start_worker(preview_only=True, repair_runtime=False)

    def _install_or_update(self) -> None:
        # TraceISO runs from this same venv; installing under it can break the
        # running session.
        if "TraceISO" in self._live_owned_titles():
            QtWidgets.QMessageBox.warning(self, "Install Dependencies", INSTALL_REFUSED_MESSAGE)
            return
        if self._check_running():
            QtWidgets.QMessageBox.information(self, "Install Dependencies", CHECK_BUSY_INSTALL_MESSAGE)
            return
        repair_runtime = self._runtime_error is not None
        confirm = QtWidgets.QMessageBox.question(
            self,
            "Install Dependencies",
            install_prompt_text(repair_runtime),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if confirm != QtWidgets.QMessageBox.Yes:
            return
        # Events kept running while the question was open: check again.
        if "TraceISO" in self._live_owned_titles():
            QtWidgets.QMessageBox.warning(self, "Install Dependencies", INSTALL_REFUSED_MESSAGE)
            return
        if self._check_running():
            QtWidgets.QMessageBox.information(self, "Install Dependencies", CHECK_BUSY_INSTALL_MESSAGE)
            return

        self._append_log("")
        self._append_log("[Setup] Installing/updating dependencies...")
        self._start_worker(preview_only=False, repair_runtime=repair_runtime)

    def _on_worker_done(self, ok: bool, message: str) -> None:
        preview_only = bool(getattr(self.worker, "preview_only", False))
        self._append_log(f"[Setup] {message}")
        self._set_busy(False)
        self._refresh_state()
        if ok or preview_only:
            # A preview changes nothing, so a failed one leaves the runtime as
            # it was: check it again rather than leave "checking runtime...".
            self._start_runtime_health_check()
        else:
            # Launch stays disabled (_refresh_state); the health check is not
            # started, so the status must say what happened.
            self.status_label.setText(SETUP_FAILED_STATUS)
            self.status_label.setStyleSheet("color: #c2410c; font-weight: 600; font-size: 14px; background: transparent;")
        if not ok:
            QtWidgets.QMessageBox.warning(self, "TraceISO Setup", message)
        else:
            QtWidgets.QMessageBox.information(self, "TraceISO Setup", message)

    def _launch_traceiso(self, auto: bool = False) -> None:
        if self._install_running():
            if not auto:
                QtWidgets.QMessageBox.warning(self, "Launch TraceISO", LAUNCH_DURING_INSTALL_MESSAGE)
            return
        if not self._can_launch:
            QtWidgets.QMessageBox.warning(
                self,
                "TraceISO Setup Required",
                f"The installation is not ready. Select {self.install_btn.text()} first.",
            )
            return

        try:
            port = _find_free_port()
        except (RuntimeError, OSError) as exc:
            QtWidgets.QMessageBox.critical(self, "Launch Failed", f"Could not launch TraceISO:\n{exc}")
            return
        import uuid
        token = 'traceiso-' + uuid.uuid4().hex
        cmd = [str(self.python_exe), "-m", "streamlit", "run", "TraceISO.py", "--server.port", str(port),
               "--server.address", "127.0.0.1", "--server.headless", "true", "--server.baseUrlPath", token]
        url = f"http://127.0.0.1:{port}/{token}"

        try:
            self._start_owned_launch(cmd, title="TraceISO", url=url)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Launch Failed", f"Could not launch TraceISO:\n{exc}")
            return

        return

    def _start_owned_launch(self, command, *, title, url=None):
        from tools.desktop_startup import OwnedLaunch
        launches = getattr(self, '_owned_launches', [])
        self._owned_launches = launches
        if any(name == title and not child.closed and child.process.poll() is None for name, child in launches):
            self._append_log(f'{title} is already starting or running.')
            return
        child = OwnedLaunch(command, cwd=str(APP_ROOT), health_url=url+'/_stcore/health' if url else None)
        launches.append((title, child))
        self._append_log(f'{title} runtime log: {child.log_path}')
        if url:
            # Only the TraceISO server has an address; other tools leave the status alone (LA1).
            self._set_traceiso_status(STARTING_STATUS)
        timer = QtCore.QTimer(self)
        child.timer = timer
        is_ready = False
        def poll():
            nonlocal is_ready
            if child.process.poll() is not None:
                code = child.process.returncode
                timer.stop(); child.close()
                if url and self._last_url == url:
                    # The address died with its server; do not offer to reopen it (H4).
                    self._last_url = None
                    self.open_browser_btn.setEnabled(False)
                    self._append_log(f'{title} stopped; its browser address is no longer available.')
                if url:
                    self._traceiso_ended()
                if code or not is_ready:
                    QtWidgets.QMessageBox.warning(self, *exit_alert(title, code, is_ready, child.log_path))
                return
            if not is_ready and child.ready():
                is_ready = True
                self._append_log(f'{title} ready.')
                if url:
                    self._last_url = url
                    self.open_browser_btn.setEnabled(True)
                    if self._open_url(url):
                        self._append_log(f'Asked the browser to open {url}.')
                        self._set_traceiso_status(RUNNING_STATUS, "ok")
                    else:
                        self._append_log(f'Could not open the browser at {url}.')
                        self._set_traceiso_status(BROWSER_OPEN_FAILED_STATUS, "warn")
            if not is_ready and time.monotonic()-child.started > 60:
                timer.stop(); child.close()
                if url:
                    self._traceiso_ended()
                QtWidgets.QMessageBox.warning(self, 'Launch Failed', f'{title} readiness timed out; child stopped.\nLog: {child.log_path}')
        timer.timeout.connect(poll)
        timer.start(250)

    def _live_owned_titles(self) -> List[str]:
        """Titles of the tools this window started that are still running."""
        titles: List[str] = []
        for title, child in getattr(self, '_owned_launches', []):
            if not child.closed and child.process.poll() is None and title not in titles:
                titles.append(title)
        return titles

    def _confirm_stop_and_exit(self, titles: List[str]) -> bool:
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Warning)
        box.setWindowTitle("Close TraceISO Launcher")
        box.setText(close_prompt_text(titles))
        stop_btn = box.addButton("Stop and exit", QtWidgets.QMessageBox.DestructiveRole)
        cancel_btn = box.addButton(QtWidgets.QMessageBox.Cancel)
        box.setDefaultButton(cancel_btn)
        box.setEscapeButton(cancel_btn)
        box.exec_()
        return box.clickedButton() is stop_btn

    def closeEvent(self, event):
        # The Close button calls self.close(), so it and the title-bar X both
        # come here.
        if self.worker is not None and self.worker.isRunning():
            # Destroying the QThread while pip works can leave a broken venv.
            QtWidgets.QMessageBox.warning(self, "Installation in progress", INSTALL_BUSY_MESSAGE)
            event.ignore()
            return
        if self._check_running():
            # Destroying a running QThread aborts the process. The check only
            # reads and takes seconds, so ask the user to close again.
            QtWidgets.QMessageBox.information(self, "Checking installation", CHECK_BUSY_CLOSE_MESSAGE)
            event.ignore()
            return
        live = self._live_owned_titles()
        if live and not self._confirm_stop_and_exit(live):
            event.ignore()
            return
        for title, child in getattr(self, '_owned_launches', []):
            child.timer.stop()
            child.close()
        event.accept()


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    window = LauncherWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
