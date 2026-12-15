# -*- coding: utf-8 -*-
"""Plot the angle between a segment and the vertical, from a single IMU.

Adapt the settings below, then run the file. 0° means that the axis is vertical.
"""
import matplotlib.pyplot as plt
import numpy as np

import pyCGM2; LOGGER = pyCGM2.LOGGER
from pyCGM2.IMU import imuFilters
from pyCGM2.IMU import imuSpecificReaders
from pyCGM2.IMU.Procedures import imuReaderProcedures
from pyCGM2.IMU.Procedures.absoluteImuAngleProcedures import VerticalAngleProcedure


# ---- settings ----
FILENAME = pyCGM2.TEST_DATA_PATH + "LowLevel/IMU/kinvent/KFORCESens20266_F2_27_E6_47_94_0E.csv"
SOURCE = "kinvent"      # "kinvent" (csv), "blueTridentCsv" or "blueTridentC3d"
DEVICE_ID = "1"         # sensor number, only for "blueTridentC3d"
AXIS = "-Y"             # sensor axis along the segment, pointing upwards: X, -X, Y, -Y, Z or -Z


def readImu(filename,source,deviceId="1"):
    """Read an IMU file.

    Args:
        filename (str): Path of the file.
        source (str): ``"kinvent"``, ``"blueTridentCsv"`` or ``"blueTridentC3d"``.
        deviceId (str, optional): Sensor number in the c3d. Defaults to "1".

    Returns:
        Tuple[imu.Imu, str]: The IMU instance and the unit of its angular velocity.
    """
    if source == "kinvent":
        procedure = imuReaderProcedures.DataframeProcedure(imuSpecificReaders.read_imu_kinventCsv(filename),None)
        gyroUnit = "deg/s"
    elif source == "blueTridentCsv":
        procedure = imuReaderProcedures.DataframeProcedure(imuSpecificReaders.read_blueTridentCsv(filename),None)
        gyroUnit = "deg/s"
    elif source == "blueTridentC3d":
        procedure = imuReaderProcedures.C3dBlueTridentProcedure(filename,deviceId)
        gyroUnit = "rad/s"
    else:
        raise ValueError(f"[pyCGM2] - source [{source}] unknown, choice: kinvent, blueTridentCsv or blueTridentC3d")

    return imuFilters.ImuReaderFilter(procedure).run(), gyroUnit


def plotVerticalAngles(angles,freq,axis):
    """Plot the inclination and the two signed angles.

    Args:
        angles (np.ndarray): Output of the ``VerticalAngleProcedure``, in degrees.
        freq (float): Sampling frequency.
        axis (str): Axis given to the ``VerticalAngleProcedure``.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    others = {"X":"YZ", "Y":"ZX", "Z":"XY"}[axis[-1]]
    time = np.arange(len(angles))/freq

    fig, (ax1,ax2) = plt.subplots(2,1,sharex=True)
    ax1.plot(time,angles[:,0])
    ax1.set_ylabel("Inclination (deg)")
    ax1.set_title(f"Angle between the sensor axis {axis} and the vertical")
    ax2.plot(time,angles[:,1],label=f"around {others[0]}")
    ax2.plot(time,angles[:,2],label=f"around {others[1]}")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Signed angle (deg)")
    ax2.legend()
    return fig


def main():
    """Read the IMU, compute its angles relative to the vertical and plot them."""
    imuInstance, gyroUnit = readImu(FILENAME,SOURCE,DEVICE_ID)

    # helps to choose AXIS : the largest component if the segment is mostly vertical
    LOGGER.logger.info(f"[pyCGM2] - median acceleration (X,Y,Z): {np.median(imuInstance.getAcceleration(),axis=0).round(2)}")

    procedure = VerticalAngleProcedure(AXIS,gyroUnit=gyroUnit)
    angles = imuFilters.ImuAbsoluteAnglesFilter(imuInstance,procedure).run()

    plotVerticalAngles(angles,imuInstance.m_freq,AXIS)
    plt.show()

    return angles


if __name__ == "__main__":
    main()
