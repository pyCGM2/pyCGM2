"""Readers of manufacturer-specific IMU csv files."""
import pandas as pd

import pyCGM2
from pyCGM2.Utils import readers


def read_blueTridentCsv(filepath: str) -> pd.DataFrame:
    """Read a Vicon Blue Trident csv file and rename its columns.

    Columns are renamed according to the ``IMU/viconBlueTrident.translators`` settings file.

    Args:
        filepath (str): Path of the csv file.

    Returns:
        pd.DataFrame: Data with pyCGM2 column labels.
    """
    imuTranslators  = readers.openFile(pyCGM2.PYCGM2_SETTINGS_FOLDER +"IMU\\","viconBlueTrident.translators")
    translators = imuTranslators["Translators"]

    df = pd.read_csv(filepath)
    
    # inverser le dict : {ancien_nom: nouveau_nom}
    rename_map = {v: k for k, v in translators.items()}

    df.rename(columns=rename_map, inplace=True)

    return df


def read_imu_kinventCsv(filepath: str) -> pd.DataFrame:
    """Read a Kinvent IMU csv file (no header) and rename its columns.

    Columns are selected and renamed according to the ``IMU/kiventKForceIMU.translators``
    settings file. Raw values are converted into physical units with ``(raw - offset) * scale``
    (quaternion without unit, acceleration in g, angular velocity in deg/s, magnetic field in µT).

    Args:
        filepath (str): Path of the csv file.

    Returns:
        pd.DataFrame: Data with only the selected columns, renamed and converted.
    """
    return convert_imu_kinventDataframe(pd.read_csv(filepath, header=None))


def convert_imu_kinventDataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Select, rename and convert the columns of a raw Kinvent table.

    ``df_raw`` holds the csv content as written by the Kinvent application (no header,
    integer columns in raw sensor counts, columns indexed from 0), for example the
    content of the csv stored in a h5 file. See :func:`read_imu_kinventCsv`.

    Args:
        df_raw (pd.DataFrame): Raw Kinvent table, columns indexed by position.

    Returns:
        pd.DataFrame: Data with only the selected columns, renamed and converted.
    """
    imuTranslators  = readers.openFile(pyCGM2.PYCGM2_SETTINGS_FOLDER +"IMU\\","kiventKForceIMU.translators")
    translators = imuTranslators["Translators"]

    # Facteurs de conversion : (offset, scale) → (raw - offset) * scale
    conversions = {
        "Quaternion.X":      (32768, 1 / 16384),       # sans unité [-2, 2]
        "Quaternion.Y":      (32768, 1 / 16384),
        "Quaternion.Z":      (32768, 1 / 16384),
        "Quaternion.R":      (32768, 1 / 16384),
        "Accel.X":           (32768, 8 / 32768),        # g
        "Accel.Y":           (32768, 8 / 32768),
        "Accel.Z":           (32768, 8 / 32768),
        "AngularVelocity.X": (32768, 2000.0 / 32768),   # deg/s
        "AngularVelocity.Y": (32768, 2000.0 / 32768),
        "AngularVelocity.Z": (32768, 2000.0 / 32768),
        "Magneto.X":         (32768, 2500.0 / 32768),   # µT
        "Magneto.Y":         (32768, 2500.0 / 32768),
        "Magneto.Z":         (32768, 2500.0 / 32768),
    }

    df = df_raw.iloc[:, list(translators.values())].copy()
    df.columns = pd.Index(list(translators.keys()))

    for label, (offset, scale) in conversions.items():
        if label in df.columns:
            df[label] = (df[label] - offset) * scale

    return df
