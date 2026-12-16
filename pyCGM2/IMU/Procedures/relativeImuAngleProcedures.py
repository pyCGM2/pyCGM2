# -*- coding: utf-8 -*-
"""Procedures computing relative angles between two IMUs."""
import numpy as np

import pyCGM2; LOGGER = pyCGM2.LOGGER
from pyCGM2.Math import euler
from pyCGM2.IMU import imu


class RelativeImuAnglesProcedure(object):
    """
    Base class for procedures to compute relative angles between two IMUs.

    This class serves as a foundation for implementing specific procedures that calculate the relative orientation
    between two IMU sensors. It can be extended to use different methods of calculating these angles.
    """
    def __init__(self):
        self.m_fixEuler =  True


class RelativeAnglesProcedure(RelativeImuAnglesProcedure):
    """
    Procedure to compute angles between two IMUs.

    The relative rotation is ``R1.T @ R2``: orientation of the second (distal) IMU expressed in the axes of the
    first (proximal) IMU. Both motions must be expressed in the same global frame.

    Args:
        representation (str, optional): Angle representation. Only "Euler" is available. Defaults to "Euler".
        eulerSequence (str, optional): Cardan sequence: XYZ, XZY, YXZ, YZX, ZXY or ZYX. Defaults to "XYZ".
    """

    def __init__(self,representation:str="Euler", eulerSequence:str="XYZ"):
        """Initializes the RelativeAnglesProcedure with the specified angle representation and Euler sequence."""
        super(RelativeAnglesProcedure, self).__init__()

        if representation != "Euler":
            raise ValueError(f"[pyCGM2] - representation [{representation}] unknown, choice: Euler")
        if eulerSequence not in euler.CARDAN_SEQUENCES:
            raise ValueError(f"[pyCGM2] - euler sequence [{eulerSequence}] unknown, choice: {', '.join(euler.CARDAN_SEQUENCES)}")

        self.m_representation = representation
        self.m_eulerSequence = eulerSequence

    @staticmethod
    def _getRotations(imuInstance:imu.Imu)->np.ndarray:
        """Rotation matrices (n,3,3) of the motion of the IMU."""
        motion = imuInstance.getMotion()
        if len(motion) == 0:
            raise ValueError("[pyCGM2] - no motion in the IMU instance: run an ImuMotionFilter first")
        return np.array([it.getRotation() for it in motion])

    def compute(self, imuInstance1:imu.Imu, imuInstance2:imu.Imu)->np.ndarray:
        """
        Compute the relative angles between two IMU instances.

        Args:
            imuInstance1 (imu.Imu): The first (proximal) IMU instance.
            imuInstance2 (imu.Imu): The second (distal) IMU instance.

        Returns:
            np.ndarray: Angles (nFrames, 3) in radians. The columns are the rotations about the X, Y and Z axes,
            whatever the sequence (for instance, with "ZYX", column 0 is the third rotation of the sequence).
        """
        R1 = self._getRotations(imuInstance1)
        R2 = self._getRotations(imuInstance2)

        nFrames = min(R1.shape[0], R2.shape[0])
        if R1.shape[0] != R2.shape[0]:
            LOGGER.logger.warning(f"[pyCGM2] - IMUs with different numbers of frames ({R1.shape[0]} vs {R2.shape[0]}): "
                                  f"angles computed over the first {nFrames} frames")

        # R1.T @ R2, for all frames
        Rrelative = np.einsum("nji,njk->nik", R1[:nFrames], R2[:nFrames])

        # angles in the order of the sequence: the unwrapping needs the middle angle in the 2nd column
        angles = euler.cardanAngles(Rrelative, self.m_eulerSequence)
        if self.m_fixEuler:
            angles = euler.unwrapCardanAngles(angles)

        # output in the X,Y,Z order (same convention as euler_*(similarOrder=False))
        jointValues = np.empty_like(angles)
        for col, axis in enumerate(self.m_eulerSequence):
            jointValues[:, "XYZ".index(axis)] = angles[:, col]

        return jointValues
