from __future__ import annotations

import logging
import pathlib
import signal
import sys
from collections.abc import Callable
from types import FrameType
from typing import TYPE_CHECKING
from typing import Any

import click

if TYPE_CHECKING:
    from neuroseq.project import Project


def _show_loading_splash(app: Any) -> Any:
    """Paint feedback before importing the scientific and plotting stack."""
    from qtpy import QtCore
    from qtpy import QtGui
    from qtpy import QtWidgets

    pixmap = QtGui.QPixmap(440, 140)
    pixmap.fill(app.palette().color(QtGui.QPalette.ColorRole.Window))
    splash = QtWidgets.QSplashScreen(pixmap)
    splash.setWindowTitle("Starting NeuroSeq")
    splash.showMessage(
        "Starting NeuroSeq…\nThe first launch may take longer to prepare caches.",
        QtCore.Qt.AlignmentFlag.AlignCenter,
        app.palette().color(QtGui.QPalette.ColorRole.WindowText),
    )
    splash.show()
    app.processEvents()
    return splash


def _install_interrupt_handlers(
    app: Any,
    *,
    timer_factory: Callable[[Any], Any] | None = None,
    signal_module: Any = signal,
) -> Any | None:
    """Keep Ctrl-C responsive while the Qt event loop is running."""
    if sys.platform == "win32":
        return None

    if timer_factory is None:
        from qtpy import QtCore

        timer = QtCore.QTimer(app)
    else:
        timer = timer_factory(app)

    def _quit_on_signal(signum: int, _frame: FrameType | None) -> None:
        logging.getLogger(__name__).info(
            "Received signal %s, quitting GUI event loop", signum
        )
        app.quit()

    signal_module.signal(signal_module.SIGINT, _quit_on_signal)
    signal_module.signal(signal_module.SIGTERM, _quit_on_signal)
    timer.setInterval(200)
    timer.timeout.connect(lambda: None)
    timer.start()
    return timer


def _plugin_cli_modules() -> list[Any]:
    """The ``cli`` modules of the device and processing plugins: command-line
    options (CLI_OPTIONS) and the tasks they run (handle_cli)."""
    import importlib

    from neuroseq.core.devices import devices
    from neuroseq.core.processing import tools

    modules = []
    for adapter in (*devices(), *tools()):
        name = type(adapter).__module__.rpartition(".")[0] + ".cli"
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name == name:
                continue  # the plugin has no command-line part
            logging.getLogger(__name__).warning(f"Plugin CLI {name} unavailable: {exc}")
            continue
        except Exception as exc:
            # A broken plugin must not keep NeuroSeq from starting.
            logging.getLogger(__name__).warning(f"Plugin CLI {name} unavailable: {exc}")
            continue
        if not callable(getattr(module, "handle_cli", None)):
            logging.getLogger(__name__).warning(
                f"Plugin CLI {name} ignored: it has no handle_cli()"
            )
            continue
        modules.append(module)
    return modules


def _with_plugin_options(command: Any) -> Any:
    """Add the plugins' command-line options to ``command``."""
    for module in reversed(_plugin_cli_modules()):
        for option in reversed(getattr(module, "CLI_OPTIONS", ())):
            command = option(command)
    return command


@click.command()
@click.option(
    "--log-level",
    default="INFO",
    type=click.Choice(
        ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], case_sensitive=False
    ),
    help="Log level",
    show_default=True,
    show_choices=True,
)
@click.option(
    "--log-file",
    default=None,
    type=click.Path(path_type=pathlib.Path, dir_okay=False, writable=True),
    help="Log to this file instead of the console",
    show_default=True,
)
@_with_plugin_options
@click.argument("filename", required=False)
def main(
    log_level: str,
    log_file: pathlib.Path | None,
    filename: str | None,
    **plugin_options: Any,
) -> None:
    for module in _plugin_cli_modules():
        if module.handle_cli(plugin_options):
            return  # the plugin's command-line task ran instead of the GUI

    from qtpy import API_NAME
    from qtpy import QtCore
    from qtpy import QtGui
    from qtpy import QtWidgets

    msg = f"Launching {API_NAME} GUI with {log_level} logging to {log_file if log_file else 'console'}"
    click.echo(msg)

    # Keep icon raster sizes on integer scale steps to reduce blur on HiDPI displays.
    if hasattr(QtGui.QGuiApplication, "setHighDpiScaleFactorRoundingPolicy"):
        QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            QtCore.Qt.HighDpiScaleFactorRoundingPolicy.RoundPreferFloor
        )
    if hasattr(QtCore.Qt.ApplicationAttribute, "AA_UseHighDpiPixmaps"):
        QtWidgets.QApplication.setAttribute(
            QtCore.Qt.ApplicationAttribute.AA_UseHighDpiPixmaps,
            True,
        )

    app = QtWidgets.QApplication(sys.argv)
    from neuroseq import console_art

    # Taskbar/dock and every top-level window, dialogs included. A QIcon
    # needs a real Qt application; Qt aborts the process without one.
    if QtGui.QGuiApplication.instance() is not None:
        app.setWindowIcon(QtGui.QIcon(str(console_art.app_icon_path())))
    app._interrupt_timer = _install_interrupt_handlers(app)
    splash = _show_loading_splash(app)
    try:
        from neuroseq.core.substrates import substrates

        for adapter in substrates():
            start = getattr(adapter, "on_app_start", None)
            if callable(start):
                start()
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s :: %(levelname)s :: %(name)s :: %(funcName)s :: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            filename=log_file,
        )
        logging.getLogger(__name__).info(msg)

        initial_project: str | pathlib.Path | Project | None = filename
        if initial_project is None:
            from neuroseq.gui_settings import GuiSettings
            from neuroseq.startup_dialog import StartupDialog
            from neuroseq.theme import apply_app_theme

            settings = GuiSettings()
            # Theme the welcome dialog before the user chooses a project.
            apply_app_theme(app, settings.theme)
            startup_dialog = StartupDialog(settings)
            splash.hide()
            if not startup_dialog.exec():
                logging.getLogger(__name__).info(
                    "Startup dialog dismissed without a choice, exiting"
                )
                return
            initial_project = (
                startup_dialog.chosen_filename or startup_dialog.chosen_project
            )
            splash.show()
            app.processEvents()

        # The welcome dialog does not need the plotting workspace. Import it
        # only after a project is chosen, with the loading message visible.
        from neuroseq.gui import Gui

        gui = Gui(filename=initial_project)
        gui.show()
        splash.finish(gui)
    finally:
        splash.close()
    logging.getLogger(__name__).info("GUI initialized, entering Qt event loop")
    app.exec()


if __name__ == "__main__":
    main()
