"""Functions shared by the IMU procedures: static detection, gravity alignment, inertial orientation.

The static detection and the gravity alignment follow ``align_dataset_to_gravity`` of the
`gaitmap <https://github.com/mad-lab-fau/gaitmap>`_ package (MIT license, MaD-Lab Erlangen).
"""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import pyCGM2; LOGGER = pyCGM2.LOGGER
from pyCGM2.IMU import imu


VERTICAL = np.array([0.0, 0.0, 1.0])

WINDOW_LENGTH = 0.7      # s
STATIC_THRESHOLD = 2.5   # deg/s

_GYRO_UNITS = {"rad/s": 1.0, "deg/s": np.pi/180.0}


def checkGyroUnit(gyroUnit:str):
    """Raise a ValueError if the unit of the gyroscope is neither ``"rad/s"`` nor ``"deg/s"``."""
    if gyroUnit not in _GYRO_UNITS:
        raise ValueError(f"[pyCGM2] - gyroscope unit [{gyroUnit}] unknown, choice: rad/s or deg/s")


def getGyroscopeInRadians(imuInstance:imu.Imu,gyroUnit:str)->np.ndarray:
    """Return the angular velocity in rad/s.

    Args:
        imuInstance (imu.Imu): The IMU instance.
        gyroUnit (str): Unit of the angular velocity stored in the instance, ``"rad/s"`` or ``"deg/s"``.
    """
    checkGyroUnit(gyroUnit)
    gyro = imuInstance.getAngularVelocity()
    # the readers fill a missing sensor with zeros : the whole trial would look static
    if not np.any(gyro):
        raise ValueError("[pyCGM2] - no gyroscope data in the IMU instance")
    return gyro * _GYRO_UNITS[gyroUnit]


def findStaticSamples(gyro:np.ndarray,freq:float,windowLength:float=WINDOW_LENGTH,
                      threshold:float=STATIC_THRESHOLD,metric:str="median")->np.ndarray:
    """Detect the static samples from the norm of the angular velocity.

    A window is static if the metric of the norm is below the threshold. A sample is static
    if it belongs to, at least, one static window.

    Args:
        gyro (np.ndarray): Angular velocity (n,3) in rad/s.
        freq (float): Sampling frequency.
        windowLength (float, optional): Length of the sliding window, in seconds. Defaults to 0.7.
        threshold (float, optional): Threshold in deg/s ((deg/s)² for "variance" and "squared_mean"). Defaults to 2.5.
        metric (str, optional): "median", "mean", "maximum", "variance" or "squared_mean". Defaults to "median".

    Returns:
        np.ndarray: Boolean mask (n,).
    """
    window = max(1, int(round(windowLength*freq)))
    norm = pd.Series(np.linalg.norm(np.rad2deg(gyro),axis=1))

    if metric == "median": values = norm.rolling(window).median()
    elif metric == "mean": values = norm.rolling(window).mean()
    elif metric == "maximum": values = norm.rolling(window).max()
    elif metric == "variance": values = norm.rolling(window).var(ddof=0)
    elif metric == "squared_mean": values = (norm**2).rolling(window).mean()
    else:
        raise ValueError(f"[pyCGM2] - metric [{metric}] unknown, choice: median, mean, maximum, variance or squared_mean")

    # rolling values are labelled with the LAST sample of the window
    ends = np.flatnonzero(values.to_numpy() <= threshold)
    counter = np.zeros(len(norm)+1)
    np.add.at(counter, ends-window+1, 1)
    np.add.at(counter, ends+1, -1)
    return np.cumsum(counter)[:-1] > 0


def unitVector(vector:np.ndarray)->np.ndarray:
    """Normalise the acceleration measuring the gravity. Raise a ValueError if it is null or not finite."""
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("[pyCGM2] - no valid accelerometer data in the IMU instance")
    return vector/norm


def shortestRotation(v1:np.ndarray,v2:np.ndarray)->np.ndarray:
    """Return the matrix of the smallest rotation R such as ``R @ v1 = v2`` (v1 and v2: unit vectors)."""
    axis = np.cross(v1,v2)
    sine = np.linalg.norm(axis)
    if sine < 1e-9:
        if np.dot(v1,v2) > 0:
            return np.eye(3)
        # opposite vectors : half-turn around any perpendicular axis
        axis = np.cross(v1, np.eye(3)[np.argmin(np.abs(v1))])
        sine = np.linalg.norm(axis)
    angle = np.arctan2(np.linalg.norm(np.cross(v1,v2)),np.dot(v1,v2))
    return Rotation.from_rotvec(axis/sine*angle).as_matrix()


def _madgwick(q:np.ndarray,acc:np.ndarray,gyro:np.ndarray,dt:float,beta:float)->np.ndarray:
    """6-axis Madgwick filter. Return the quaternions (w,x,y,z), world <- sensor; the first one is q."""
    out = np.empty((len(acc),4))
    out[0] = q
    w,x,y,z = q
    norms = np.linalg.norm(acc,axis=1)
    for i in range(1,len(acc)):
        # angular velocity between the samples i-1 and i
        gx,gy,gz = gyro[i-1]
        dw = 0.5*(-x*gx - y*gy - z*gz)
        dx = 0.5*(w*gx + y*gz - z*gy)
        dy = 0.5*(w*gy - x*gz + z*gx)
        dz = 0.5*(w*gz + x*gy - y*gx)

        if norms[i] > 0 and beta > 0:
            ax,ay,az = acc[i]/norms[i]
            f1 = 2*(x*z - w*y) - ax
            f2 = 2*(w*x + y*z) - ay
            f3 = 1 - 2*(x*x + y*y) - az
            sw = -2*y*f1 + 2*x*f2
            sx = 2*z*f1 + 2*w*f2 - 4*x*f3
            sy = -2*w*f1 + 2*z*f2 - 4*y*f3
            sz = 2*x*f1 + 2*y*f2
            s = (sw*sw + sx*sx + sy*sy + sz*sz)**0.5
            if s > 1e-12:
                dw -= beta*sw/s; dx -= beta*sx/s; dy -= beta*sy/s; dz -= beta*sz/s

        w += dw*dt; x += dx*dt; y += dy*dt; z += dz*dt
        n = (w*w + x*x + y*y + z*z)**0.5
        w /= n; x /= n; y /= n; z /= n
        out[i] = w,x,y,z
    return out


def computeInertialRotations(imuInstance:imu.Imu,gyroUnit:str,beta:float=0.05)->np.ndarray:
    """Compute the orientation of the IMU from its gyroscope and its accelerometer.

    The orientation is initialised with the gravity measured during the quietest window, then
    integrated forward and backward with a Madgwick filter. The heading is arbitrary.

    Args:
        imuInstance (imu.Imu): The IMU instance.
        gyroUnit (str): Unit of the angular velocity, ``"rad/s"`` or ``"deg/s"``.
        beta (float, optional): Weight of the accelerometer correction (rad/s). Defaults to 0.05.

    Returns:
        np.ndarray: Rotation matrices (n,3,3), world (Z up) <- sensor.
    """
    gyro = getGyroscopeInRadians(imuInstance,gyroUnit)
    acc = imuInstance.getAcceleration()
    if not (np.isfinite(gyro).all() and np.isfinite(acc).all()):
        raise ValueError("[pyCGM2] - the IMU instance contains NaN values: fill the gaps before computing the orientation")

    # initialised at the centre of the quietest window: the median also accepts as static
    # the windows partly moving, the edges of a static phase are then not reliable
    window = min(max(1,int(round(WINDOW_LENGTH*imuInstance.m_freq))),len(acc))
    quietness = pd.Series(np.linalg.norm(np.rad2deg(gyro),axis=1)).rolling(window).median().to_numpy()[window-1:]
    first = int(np.argmin(quietness))
    if quietness[first] > STATIC_THRESHOLD:
        LOGGER.logger.warning("[pyCGM2] - no static phase detected: the orientation is initialised with "
                              f"the quietest window ({quietness[first]:.1f} deg/s)")
    start = first + window//2
    gravity = unitVector(np.median(acc[first:first+window],axis=0))

    q = Rotation.from_matrix(shortestRotation(gravity,VERTICAL)).as_quat()[[3,0,1,2]]
    dt = 1.0/imuInstance.m_freq
    forward = _madgwick(q,acc[start:],gyro[start:],dt,beta)
    # reversed time : opposite angular velocity, still taken between the two samples
    backward = _madgwick(q,acc[start::-1],-np.roll(gyro[start::-1],-1,axis=0),dt,beta)
    quaternions = np.concatenate([backward[:0:-1],forward])
    return Rotation.from_quat(quaternions[:,[1,2,3,0]]).as_matrix()
