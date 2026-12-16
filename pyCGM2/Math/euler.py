"""
Module contains functions for working with euler angles

"""
import math
import numpy as np
import copy

from typing import List, Tuple, Dict, Optional,Union

def wrapEulerTo(inputAngles:np.ndarray, Dest:np.ndarray):
    """
    Correct Euler angles to wrap around the target values.

    Args:
        inputAngles (np.ndarray): Current Euler angle values.
        Dest (np.ndarray): Targeted Euler angle values to wrap to.

    Returns:
        np.ndarray: Corrected Euler angles wrapped to the target values.
    """

    an = copy.copy(inputAngles)
    bn = copy.copy(inputAngles)

    d1, an = _FixEuler(Dest, an)

    bn = bn * np.array([1, -1, 1]) + np.pi
    f1, bn = _FixEuler(Dest, bn)

    if f1 < d1:
        OutputAngles = bn
    else:
        OutputAngles = an

    return OutputAngles


CARDAN_SEQUENCES = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")


def cardanAngles(matrices:np.ndarray, sequence:str)->np.ndarray:
    """
    Vectorized decomposition of rotation matrices with a Cardan sequence (mobile axes).

    ``R = R_i(a1) @ R_j(a2) @ R_k(a3)`` with ``sequence = "ijk"``. Same results as the
    functions ``euler_xyz`` ... ``euler_zyx``, except at the gimbal lock, where the third
    angle is set to 0.

    Args:
        matrices (np.ndarray): Rotation matrices, (3,3) or (n,3,3).
        sequence (str): One of ``CARDAN_SEQUENCES``.

    Returns:
        np.ndarray: Angles (n,3) in radians, in the order of the sequence.
    """
    if sequence not in CARDAN_SEQUENCES:
        raise ValueError(f"[pyCGM2] - euler sequence [{sequence}] unknown, choice: {', '.join(CARDAN_SEQUENCES)}")

    R = np.asarray(matrices, dtype=float).reshape(-1, 3, 3)
    i, j, k = ("XYZ".index(axis) for axis in sequence)
    eps = 1.0 if (j - i) % 3 == 1 else -1.0  # +1 for a cyclic sequence (XYZ, YZX, ZXY)

    a2 = np.arcsin(np.clip(eps*R[:, i, k], -1.0, 1.0))
    a1 = np.arctan2(-eps*R[:, j, k], R[:, k, k])
    a3 = np.arctan2(-eps*R[:, i, j], R[:, i, i])

    # gimbal lock: only a1 +/- a3 is defined -> a3 = 0, a1 from R = R_i(a1) @ R_j(a2)
    lock = np.abs(np.cos(a2)) <= np.spacing(np.single(1))*10
    if lock.any():
        a1[lock] = np.arctan2(eps*R[lock, k, j], R[lock, j, j])
        a3[lock] = 0.0

    return np.column_stack([a1, a2, a3])


def unwrapCardanAngles(angles:np.ndarray, start:Optional[np.ndarray]=None)->np.ndarray:
    """
    Continuity of Cardan angles over time: same rule as ``wrapEulerTo`` applied frame by frame.

    At each frame, the angles are wrapped to the previous frame, choosing between the two
    equivalent solutions ``(a1, a2, a3)`` and ``(a1+pi, pi-a2, a3+pi)``.

    Args:
        angles (np.ndarray): Angles (n,3) in radians, **in the order of the sequence**
            (the second column must be the middle angle of the sequence).
        start (Optional[np.ndarray]): Reference of the first frame. Defaults to (0,0,0).

    Returns:
        np.ndarray: Unwrapped angles (n,3).
    """
    twoPi = 2.0*np.pi
    angles = np.asarray(angles, dtype=float)
    alternative = angles*np.array([1.0, -1.0, 1.0]) + np.pi

    def _wrap(values, dest):
        return [v + twoPi*math.floor((d - v + np.pi)/twoPi) for v, d in zip(values, dest)]

    out = np.empty_like(angles)
    dest = [0.0, 0.0, 0.0] if start is None else list(start)
    for n, (current, other) in enumerate(zip(angles.tolist(), alternative.tolist())):
        an = _wrap(current, dest)
        bn = _wrap(other, dest)
        if max(abs(d - b) for d, b in zip(dest, bn)) < max(abs(d - a) for d, a in zip(dest, an)):
            an = bn
        out[n] = an
        dest = an

    return out


def _FixEuler(Dest, Curr):
    """
    Internal function to fix Euler angles with respect to a destination angle.

    Args:
        Dest (np.ndarray): Destination Euler angles.
        Curr (np.ndarray): Current Euler angles to be adjusted.

    Returns:
        Tuple[float, np.ndarray]: The distance and adjusted Euler angles.
    """
    Changed = Curr + np.pi*2 * np.floor((Dest - Curr + np.pi)/(np.pi*2))
    Distance = np.max(abs(Dest - Changed))

    return Distance, Changed


def _safeArcsin(Value):
    """
    Safe computation of arcsin, ensuring the input value is within valid range.

    Args:
        Value (float): Input value for arcsin computation.

    Returns:
        float: Result of the arcsin computation.
    """
    if np.abs(Value) > 1:
        Value = np.max(np.array([np.min(np.array([Value, 1])), -1]))

    return np.arcsin(Value)


def euler_xyz(Matrix:np.ndarray, similarOrder:bool=True):
    """
    Decompose a rotation matrix using the XYZ Euler sequence.

    Args:
        Matrix (np.ndarray): Rotation matrix to decompose.
        similarOrder (bool, optional): Flag to return outputs mapping the XYZ sequence. Defaults to True.

    Returns:
        Tuple[float, float, float]: Euler angles (XYZ) derived from the rotation matrix.
    """
    # python translation  of the matlab pig .

    Euler2 = _safeArcsin(Matrix[0, 2])
    if(np.abs(np.cos(Euler2)) > np.spacing(np.single(1))*10):
      Euler1 = np.arctan2(-Matrix[1, 2], Matrix[2, 2])
      Euler3 = np.arctan2(-Matrix[0, 1], Matrix[0, 0])
    else:
      if(Euler2 > 0):
        Euler1 = np.arctan2(Matrix[1, 0], Matrix[1, 1])
      else:
        Euler1 = -np.arctan2(Matrix[0, 1], Matrix[1, 1])
      Euler3 = 0

    if similarOrder:
        return Euler1, Euler2, Euler3
    else:
        return Euler1, Euler2, Euler3


def euler_xzy(Matrix:np.ndarray, similarOrder:bool=True):
    """
    Decompose a rotation matrix using the YZX Euler sequence.

    Args:
        Matrix (np.ndarray): Rotation matrix to decompose.
        similarOrder (bool, optional): Flag to return outputs mapping the YZX sequence. Defaults to True.

    Returns:
        Tuple[float, float, float]: Euler angles (YZX) derived from the rotation matrix.
    """

    Euler3 = _safeArcsin(-Matrix[0, 1])
    if(np.abs(np.cos(Euler3)) > np.spacing(np.single(1))*10):
      Euler1 = np.arctan2(Matrix[2, 1], Matrix[1, 1])
      Euler2 = np.arctan2(Matrix[0, 2], Matrix[0, 0])
    else:
      if(Euler3 > 0):
        Euler1 = np.arctan2(-Matrix[2, 0], Matrix[2, 2])
      else:
        Euler1 = -np.arctan2(-Matrix[2, 0], Matrix[2, 2])
      Euler2 = 0

    if similarOrder:
        return Euler1, Euler3, Euler2
    else:
        return Euler1, Euler2, Euler3


def euler_yxz(Matrix:np.ndarray, similarOrder:bool=True):
    """
    Decompose a rotation matrix using the YXZ Euler sequence.

    Args:
        Matrix (np.ndarray): Rotation matrix to decompose.
        similarOrder (bool, optional): Flag to return outputs mapping the YXZ sequence. Defaults to True.

    Returns:
        Tuple[float, float, float]: Euler angles (YXZ) derived from the rotation matrix.
    """

    Euler1 = _safeArcsin(-Matrix[1, 2])
    if(np.abs(np.cos(Euler1)) > np.spacing(np.single(1))*10):
      Euler2 = np.arctan2(Matrix[0, 2], Matrix[2, 2])
      Euler3 = np.arctan2(Matrix[1, 0], Matrix[1, 1])
    else:
      if(Euler1 > 0):
        Euler2 = np.arctan2(-Matrix[0, 1], Matrix[0, 0])
      else:
        Euler2 = -np.arctan2(-Matrix[0, 1], Matrix[0, 0])
      Euler3 = 0

    if similarOrder:
        return Euler2, Euler1, Euler3
    else:
        return Euler1, Euler2, Euler3


def euler_yzx(Matrix:np.ndarray, similarOrder:bool=True):
    """
    Decompose a rotation matrix using the ZYX Euler sequence.

    Args:
        Matrix (np.ndarray): Rotation matrix to decompose.
        similarOrder (bool, optional): Flag to return outputs mapping the ZYX sequence. Defaults to True.

    Returns:
        Tuple[float, float, float]: Euler angles (ZYX) derived from the rotation matrix.
    """

    Euler3 = _safeArcsin(Matrix[1, 0])
    if(np.abs(np.cos(Euler3)) > np.spacing(np.single(1))*10):
      Euler1 = np.arctan2(-Matrix[1, 2], Matrix[1, 1])
      Euler2 = np.arctan2(-Matrix[2, 0], Matrix[0, 0])
    else:
      if(Euler3 > 0):
        Euler2 = np.arctan2(Matrix[2, 1], Matrix[2, 2])
      else:
        Euler2 = -np.arctan2(Matrix[2, 1], Matrix[2, 2])
      Euler1 = 0

    if similarOrder:
        return Euler2, Euler3, Euler1
    else:
        return Euler1, Euler2, Euler3


def euler_zxy(Matrix:np.ndarray, similarOrder:bool=True):
    """
    Decompose a rotation matrix using the ZXY Euler sequence.

    Args:
        Matrix (np.ndarray): Rotation matrix to decompose.
        similarOrder (bool, optional): Flag to return outputs mapping the ZXY sequence. Defaults to True.

    Returns:
        Tuple[float, float, float]: Euler angles (ZXY) derived from the rotation matrix.
    """

    Euler1 = _safeArcsin(Matrix[2, 1])
    if(np.abs(np.cos(Euler1)) > np.spacing(np.single(1))*10):
      Euler2 = np.arctan2(-Matrix[2, 0], Matrix[2, 2])
      Euler3 = np.arctan2(-Matrix[0, 1], Matrix[1, 1])
    else:
      if(Euler1 > 0):
        Euler3 = np.arctan2(Matrix[0, 2], Matrix[0, 0])
      else:
        Euler3 = -np.arctan2(Matrix[0, 2], Matrix[0, 0])
      Euler2 = 0

    if similarOrder:
        return Euler3, Euler1, Euler2
    else:
        return Euler1, Euler2, Euler3


def euler_zyx(Matrix, similarOrder:bool=True):
    """
    Decompose a rotation matrix using the XZY Euler sequence.

    Args:
        Matrix (np.ndarray): Rotation matrix to decompose.
        similarOrder (bool, optional): Flag to return outputs mapping the XZY sequence. Defaults to True.

    Returns:
        Tuple[float, float, float]: Euler angles (XZY) derived from the rotation matrix.
    """

    Euler2 = _safeArcsin(-Matrix[2, 0])
    if(np.abs(np.cos(Euler2)) > np.spacing(np.single(1))*10):
      Euler1 = np.arctan2(Matrix[2, 1], Matrix[2, 2])
      Euler3 = np.arctan2(Matrix[1, 0], Matrix[0, 0])
    else:
      if(Euler2 > 0):
        Euler3 = np.arctan2(-Matrix[0, 1], Matrix[0, 2])
      else:
        Euler3 = -np.arctan2(-Matrix[0, 1], Matrix[0, 2])
      Euler1 = 0

    if similarOrder:
        return Euler3, Euler2, Euler1
    else:
        return Euler1, Euler2, Euler3
