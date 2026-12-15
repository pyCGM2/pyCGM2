"""Procedures aligning the axes of an IMU."""
import numpy as np

import pyCGM2; LOGGER = pyCGM2.LOGGER
from pyCGM2.IMU import imu
from pyCGM2.IMU import imuTools

from typing import Optional


class ImuAlignmentProcedure(object):
    """
    Base class for procedures to align the axes of an IMU.
    """
    def __init__(self):
        pass


class GravityAlignmentProcedure(ImuAlignmentProcedure):
    """
    Align the Z axis of an IMU with the gravity measured during the static phases.

    Same method as ``align_dataset_to_gravity`` of the gaitmap package: the gravity is the median
    acceleration of the static samples, and the IMU is rotated with the smallest rotation which
    brings it on the Z axis (upwards). The heading, i.e. the rotation around the vertical, is not corrected.

    Args:
        gyroUnit (str): Unit of the angular velocity: ``"rad/s"`` (Blue Trident c3d) or ``"deg/s"`` (Blue Trident and Kinvent csv).
        windowLength (float, optional): Length of the static window, in seconds. Defaults to 0.7.
        threshold (float, optional): Static threshold on the norm of the angular velocity, in deg/s. Defaults to 2.5.
        metric (str, optional): Metric compared with the threshold: "median", "mean", "maximum", "variance" or "squared_mean". Defaults to "median".
        calibrationImu (Optional[imu.Imu], optional): The same sensor recorded, not aligned, in a static trial. Defaults to None, the static phases are searched in the IMU to align.
    """
    def __init__(self,gyroUnit:str,windowLength:float=imuTools.WINDOW_LENGTH,
                 threshold:float=imuTools.STATIC_THRESHOLD,metric:str="median",
                 calibrationImu:Optional[imu.Imu]=None):
        """Initializes the GravityAlignmentProcedure with the parameters of the static detection."""
        super(GravityAlignmentProcedure, self).__init__()
        imuTools.checkGyroUnit(gyroUnit)

        self.m_gyroUnit = gyroUnit
        self.m_windowLength = windowLength
        self.m_threshold = threshold
        self.m_metric = metric
        self.m_calibrationImu = calibrationImu

    def compute(self,imuInstance:imu.Imu)->np.ndarray:
        """
        Compute the rotation aligning the IMU with the gravity.

        Args:
            imuInstance (imu.Imu): The IMU instance to align.

        Returns:
            np.ndarray: Rotation matrix (aligned sensor <- current sensor).

        Raises:
            ValueError: If there is no static phase, no gyroscope or no accelerometer.
        """
        source = imuInstance if self.m_calibrationImu is None else self.m_calibrationImu

        gyro = imuTools.getGyroscopeInRadians(source,self.m_gyroUnit)
        static = imuTools.findStaticSamples(gyro,source.m_freq,self.m_windowLength,self.m_threshold,self.m_metric)
        if not static.any():
            raise ValueError("[pyCGM2] - no static phase detected. Adapt windowLength, threshold or metric, "
                             "or use a static trial with the argument calibrationImu")

        gravity = imuTools.unitVector(np.median(source.getAcceleration()[static],axis=0))
        if self.m_calibrationImu is not None:
            # both expressed in the raw sensor, then in the current axes of the IMU to align
            gravity = imuInstance.m_alignment @ source.m_alignment.T @ gravity

        return imuTools.shortestRotation(gravity,imuTools.VERTICAL)
