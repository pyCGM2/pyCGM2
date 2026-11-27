"""Building and execution of *pipe* sessions (moveck Pipe command-line tool)."""
import os
import subprocess
from pathlib import Path
from jinja2 import Environment, BaseLoader
from pyCGM2.Utils import files
from pyCGM2.flow import settingsHandler
from collections.abc import Iterable
import pyCGM2

LOGGER = pyCGM2.LOGGER


TEMPLATE = """Trials:
{% for trial in trials %}  - Name : {{ trial.name }}
    MeasurementType : {{ trial.measurement_type }}
    Filename : {{ trial.filename }}
{% if not loop.last %}
{% endif %}{% endfor %}
"""
def build_trial(data_path,filename,type):
            """Build the description of a trial for a Pipe session file.

            Args:
                data_path (str): Folder of the trial.
                filename (str): Trial filename.
                type (str): Measurement type (``"Static"`` or ``"Dynamic"``).

            Returns:
                dict: Trial description (``name``, ``measurement_type``, ``filename``).
            """
            return {
                "name": filename,
                "measurement_type": type,
                "filename": data_path+"/"+filename,
            }


class PipeSessionSingleFileProcedure(object):
    """Build a Pipe session from a single trial.

    Args:
        trial_name (str): Trial filename.
        type (str, optional): Measurement type. Defaults to ``"Dynamic"``.
    """

    def __init__(self, trial_name, type="Dynamic"):
        self.m_trial_name = trial_name
        self.m_type = type

    def run(self, data_path):
        """Render the session file content.

        Args:
            data_path (str): Folder of the trial.

        Returns:
            str: YAML content of the session.
        """
        trial = [build_trial(data_path, self.m_trial_name, self.m_type)]

        env = Environment(loader=BaseLoader(), trim_blocks=False, lstrip_blocks=False)
        render= env.from_string(TEMPLATE).render(trials=trial)

        return render


class PipeSessionMultipleFileProcedure(object):
    """Build a Pipe session from several trials of the same folder.

    Duplicated filenames are listed once, in their first order of appearance.

    Args:
        trial_names (list of str): Trial filenames (with their ``.c3d`` extension).
        type (str, optional): Measurement type of every trial. Defaults to ``"Dynamic"``.

    Raises:
        ValueError: if ``trial_names`` is empty.

    Example:

    .. code-block:: python

        mp = PipeSessionMultipleFileProcedure(["jump 01.c3d", "jump 02.c3d"], type="Dynamic")
        PipeSessionBuilderFilter(mp).run(data_path)  # writes data_path/pipe/_session.yaml
    """

    def __init__(self, trial_names, type="Dynamic"):
        self.m_trial_names = list(dict.fromkeys(trial_names))
        if not self.m_trial_names:
            raise ValueError("PipeSessionMultipleFileProcedure needs at least one trial")
        self.m_type = type

    def run(self, data_path):
        """Render the session file content.

        Args:
            data_path (str): Folder of the trials.

        Returns:
            str: YAML content of the session.
        """
        trials = [build_trial(data_path, name, self.m_type) for name in self.m_trial_names]

        env = Environment(loader=BaseLoader(), trim_blocks=False, lstrip_blocks=False)
        return env.from_string(TEMPLATE).render(trials=trials)




class PipeSessionFlowUserSettingsProcedure(object):
    """Build a Pipe session from *flow* user settings (calibration and fitting trials).

    Args:
        user_settings (dict): flow user settings.
    """

    def __init__(self, user_settings):
        self.m_user_settings = user_settings

    def run(self, data_path):
        """Render the session file content.

        Args:
            data_path (str): Folder of the trials.

        Returns:
            str: YAML content of the session.
        """

        


        calibrationTrialNames = settingsHandler.get_CalibrationTrials(self.m_user_settings)
        fittingTrialNames = settingsHandler.get_FittingTrials(self.m_user_settings)


        staticTrials = [build_trial(data_path, filename, "Static") for filename in calibrationTrialNames]
        fittingTrials = [build_trial(data_path, filename, "Dynamic") for filename in fittingTrialNames]

        trials = staticTrials + fittingTrials


        env = Environment(loader=BaseLoader(), trim_blocks=False, lstrip_blocks=False)
        render= env.from_string(TEMPLATE).render(trials=trials)

    
        return render






class PipeSessionBuilderFilter(object):
    """Filter writing the YAML session file of a Pipe session.

    The file is written in the ``pipe`` sub-folder of the data path.

    Args:
        procedure: Session procedure (:class:`PipeSessionSingleFileProcedure`,
            :class:`PipeSessionMultipleFileProcedure` or
            :class:`PipeSessionFlowUserSettingsProcedure`).
    """


    def __init__(self, procedure):
        self.m_procedure = procedure


    def run(self,data_path):
        """Render and write the session file.

        Args:
            data_path (str): Data folder.
        """
        render = self.m_procedure.run(data_path)
    
        files.createDir(data_path+"pipe")

        if isinstance(self.m_procedure,PipeSessionFlowUserSettingsProcedure):
            sessionPathFile = data_path+"pipe\\pipe_flow_session.yaml"
        else:
            sessionPathFile = data_path+"pipe\\_session.yaml"

        Path(sessionPathFile).write_text(render, encoding="utf-8") 


def run_pipe(
    environment,
    dependencies_folder,
    pipeline,
    destination,
    session,
    source,
    overwrite=True,
    quiet=False,
    pipe_exe=None,
    check=False,
    timeout=None,
):
    """Build and run the Pipe command.

    Args:
        environment (str | Path): Environment file.
        dependencies_folder (str | Path | Iterable[str | Path]): Folder(s) of the
            pipeline dependencies. Each folder is passed with its own ``-f`` flag.
        pipeline (str): Pipeline name.
        destination (str | Path): Output (h5) file.
        session (str | Path): Session (YAML) file.
        source (str | Path): Source folder.
        overwrite (bool, optional): Overwrite the destination. Defaults to True.
        quiet (bool, optional): Quiet mode. Defaults to False.
        pipe_exe (str | Path, optional): Path of the Pipe executable.
            Defaults to the ``PIPE_EXE`` environment variable.
        check (bool, optional): Raise ``CalledProcessError`` on non-zero exit.
            Defaults to False.
        timeout (float, optional): Timeout in seconds. Defaults to None.

    Returns:
        subprocess.CompletedProcess: Result of the command.

    Raises:
        FileNotFoundError: If the Pipe executable cannot be found.
        ValueError: If no dependencies folder is given.

    Example:

    .. code-block:: python

        result = run_pipe(
            environment=MOVECK_BASE / envFile,
            dependencies_folder=[MOVECK_BASE / "pipelines", MOVECK_BASE / "custom"],
            pipeline=pipelineName,
            destination=f"{main_path}/{output_h5file}",
            session=f"{main_path}/{output_file}",  # the generated YAML
            source=session_path,
            overwrite=True,
            quiet=True,
        )
    """



    def _as_list(value):
        """Return a list of str from a single path or an iterable of paths."""
        if isinstance(value, (str, Path)):
            return [str(value)]
        if isinstance(value, Iterable):
            return [str(v) for v in value]
        raise TypeError(f"Unsupported type for path(s): {type(value)!r}")

    pipe_exe = pipe_exe or os.getenv("PIPE_EXE")
    if not pipe_exe:
        raise FileNotFoundError(
            "Pipe executable not defined: pass `pipe_exe` or set PIPE_EXE."
        )
    if not Path(pipe_exe).is_file():
        raise FileNotFoundError(f"Pipe executable not found: {pipe_exe}")

    folders = _as_list(dependencies_folder)
    if not folders:
        raise ValueError("At least one dependencies folder is required.")

    cmd = [str(pipe_exe), "-e", str(environment)]
    for folder in folders:
        cmd += ["-f", folder]
    cmd += [
        "-p", str(pipeline),
        "-d", str(destination),
        "-i", str(session),
        "-r", str(source),
    ]
    if overwrite:
        cmd.append("-o")
    if quiet:
        cmd.append("-q")

    LOGGER.logger.debug("Pipe command: %s", subprocess.list2cmdline(cmd))

    result = subprocess.run(
        cmd, capture_output=True, text=True, check=check, timeout=timeout
    )
    if result.returncode != 0:
        LOGGER.logger.error("Pipe failed (code %s):\n%s", result.returncode, result.stderr)
    return result
    

    