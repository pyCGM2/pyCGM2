"""Procedures computing the absolute angles of a single IMU."""
import numpy as np

import pyCGM2; LOGGER = pyCGM2.LOGGER
from pyCGM2.IMU import imu
from pyCGM2.IMU import imuTools


class AbsoluteImuAnglesProcedure(object):
    """
    Base class for procedures to compute the absolute angles of an IMU.
    """
    def __init__(self):
        pass


class VerticalAngleProcedure(AbsoluteImuAnglesProcedure):
    """
    Compute the angle between an axis of the IMU and the vertical.

    0° means that the axis is vertical: the static posture is not zeroed. The angle does not depend on
    the heading, and is the same before and after the alignment of the IMU with the gravity.

    Args:
        axis (str): Longitudinal axis of the segment, pointing upwards, in the raw axes of the sensor: "X", "-X", "Y", "-Y", "Z" or "-Z".
        gyroUnit (str): Unit of the angular velocity: ``"rad/s"`` (Blue Trident c3d) or ``"deg/s"`` (Blue Trident and Kinvent csv).
        orientation (str, optional): ``"sensor"`` uses the motion of the IMU, ``"inertial"`` computes it from the gyroscope and the accelerometer, ``"auto"`` uses the motion only if it agrees with the gravity. Defaults to "auto".
        tolerance (float, optional): Largest deviation from the gravity accepted by "auto", in degrees. Defaults to 5.
        beta (float, optional): Weight of the accelerometer in the inertial orientation. Defaults to 0.05.
    """
    def __init__(self,axis:str,gyroUnit:str,orientation:str="auto",tolerance:float=5.0,beta:float=0.05):
        """Initializes the VerticalAngleProcedure with the axis of the sensor and the origin of its orientation."""
        super(VerticalAngleProcedure, self).__init__()
        if axis not in ["X","-X","Y","-Y","Z","-Z"]:
            raise ValueError(f"[pyCGM2] - axis [{axis}] unknown, choice: X, -X, Y, -Y, Z or -Z")
        if orientation not in ["auto","sensor","inertial"]:
            raise ValueError(f"[pyCGM2] - orientation [{orientation}] unknown, choice: auto, sensor or inertial")
        imuTools.checkGyroUnit(gyroUnit)

        self.m_axis = axis
        self.m_gyroUnit = gyroUnit
        self.m_orientation = orientation
        self.m_tolerance = tolerance
        self.m_beta = beta

    def _deviationFromGravity(self,imuInstance:imu.Imu,rotations:np.ndarray)->float:
        """Angle (deg) between the vertical and the mean acceleration expressed in the global frame."""
        acc = np.einsum("nij,nj->ni",rotations,imuInstance.getAcceleration())
        gyro = imuTools.getGyroscopeInRadians(imuInstance,self.m_gyroUnit)
        static = imuTools.findStaticSamples(gyro,imuInstance.m_freq)
        mean = imuTools.unitVector(np.nanmean(acc[static] if static.any() else acc,axis=0))
        return np.rad2deg(np.arccos(np.clip(mean[2],-1,1)))

    def _getRotations(self,imuInstance:imu.Imu)->np.ndarray:
        """Rotation matrices (n,3,3), world (Z up) <- current sensor."""
        if self.m_orientation != "inertial":
            motion = imuInstance.getMotion()
            if len(motion) == imuInstance.getAcceleration().shape[0]:
                rotations = np.array([it.getRotation() for it in motion])
                if self.m_orientation == "sensor":
                    return rotations
                deviation = self._deviationFromGravity(imuInstance,rotations)
                if deviation <= self.m_tolerance:
                    return rotations
                LOGGER.logger.warning(f"[pyCGM2] - the sensor orientation deviates from the gravity ({deviation:.1f} deg): "
                                      "orientation computed from the gyroscope and the accelerometer")
            elif self.m_orientation == "sensor":
                raise ValueError("[pyCGM2] - no orientation in the IMU instance, or not the same number of frames as the acceleration")

        return imuTools.computeInertialRotations(imuInstance,self.m_gyroUnit,beta=self.m_beta)

    def compute(self,imuInstance:imu.Imu)->np.ndarray:
        """
        Compute the angles of the IMU relative to the vertical.

        Args:
            imuInstance (imu.Imu): The IMU instance, aligned or not.

        Returns:
            np.ndarray: Angles (n,3) in degrees. Column 0: inclination, from 0 to 180. Columns 1 and 2:
            signed angles, from -180 to 180, around the two other axes of the raw sensor, in the order
            Y,Z for the X axis, Z,X for Y and X,Y for Z. One of them is the inclination, with its sign,
            if the movement occurs only around this axis.
        """
        # vertical expressed in the raw sensor
        vertical = self._getRotations(imuInstance)[:,2,:] @ imuInstance.m_alignment

        sign = -1 if self.m_axis[0] == "-" else 1
        long = "XYZ".index(self.m_axis[-1])
        first, second = (long+1)%3, (long+2)%3

        along = sign*vertical[:,long]
        inclination = np.arctan2(np.hypot(vertical[:,first],vertical[:,second]),along)
        aroundFirst = np.arctan2(sign*vertical[:,second],along)
        aroundSecond = np.arctan2(-sign*vertical[:,first],along)

        return np.rad2deg(np.column_stack([inclination,aroundFirst,aroundSecond]))
