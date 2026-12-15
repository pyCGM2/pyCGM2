# coding: utf-8
#pytest -s --disable-pytest-warnings  test_ImuGravity.py
"""Gravity alignment and angle to the vertical, on synthetic signals of known inclination."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pyCGM2
from pyCGM2.Model import frame
from pyCGM2.IMU import imu, imuFilters, imuSpecificReaders, imuTools
from pyCGM2.IMU.Procedures import imuMotionProcedure, imuReaderProcedures
from pyCGM2.IMU.Procedures.imuAlignmentProcedures import GravityAlignmentProcedure
from pyCGM2.IMU.Procedures.absoluteImuAngleProcedures import VerticalAngleProcedure

FREQ = 100
AXES = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}


def swing(amplitude=40.0, rest=2.0, moving=10.0, offset=0.0):
    """Inclination (deg): rest, then oscillation, then rest."""
    n0, n1 = int(rest * FREQ), int(moving * FREQ)
    t = np.arange(n1) / FREQ
    move = amplitude * 0.5 * (1 - np.cos(2 * np.pi * 0.5 * t))
    return offset + np.concatenate([np.zeros(n0), move, np.zeros(n0)])


def make_imu(rotations, unit="deg/s", motion=False, bias=0.0):
    """Ideal IMU from its orientation (world, Z up <- sensor)."""
    acc = rotations.inv().apply([0, 0, 9.81])
    gyro = np.zeros_like(acc)
    gyro[:-1] = (rotations[:-1].inv() * rotations[1:]).as_rotvec() * FREQ + bias
    gyro[-1] = bias
    if unit == "deg/s":
        gyro = np.rad2deg(gyro)
    instance = imu.Imu(FREQ, acc, gyro, np.tile([1.0, 2.0, 3.0], (len(acc), 1)))
    if motion:
        for matrix in rotations.as_matrix():
            f = frame.Frame()
            f.setRotation(matrix)
            instance.m_motion.append(f)
    return instance


def vertical_angles(instance, axis="Z", unit="deg/s", **kwargs):
    proc = VerticalAngleProcedure(axis, gyroUnit=unit, **kwargs)
    return imuFilters.ImuAbsoluteAnglesFilter(instance, proc).run()


def align(instance, unit="deg/s", **kwargs):
    imuFilters.ImuAlignmentFilter(instance, GravityAlignmentProcedure(unit, **kwargs)).run()


def tilted(angles, about="X", heading=0.0):
    return Rotation.from_euler("Z", heading, degrees=True) * Rotation.from_rotvec(
        np.outer(angles, AXES[about]), degrees=True)


class Test_GravityAlignment:
    @pytest.mark.parametrize("unit", ["deg/s", "rad/s"])
    def test_static_gravity_on_Z(self, unit):
        instance = make_imu(tilted(swing(offset=25)), unit)
        rotation = tilted([25.0]).as_matrix()[0]
        gyro = instance.getAngularVelocity().copy()
        align(instance, unit)
        np.testing.assert_allclose(instance.getAcceleration()[:200], np.tile([0, 0, 9.81], (200, 1)), atol=1e-6)
        np.testing.assert_allclose(instance.m_alignment, rotation, atol=1e-6)
        np.testing.assert_allclose(instance.getAngularVelocity(), gyro @ rotation.T, atol=1e-6)
        np.testing.assert_allclose(instance.getMagnetometer()[0], rotation @ [1, 2, 3], atol=1e-6)

    def test_threshold_is_in_degrees_whatever_the_gyro_unit(self):
        # constant 30 deg/s = 0.52 rad/s : below 2.5 if the unit was ignored
        instance = make_imu(tilted(np.arange(500) * 0.3), "rad/s")
        with pytest.raises(ValueError, match="static"):
            align(instance, "rad/s")

    def test_upside_down(self):
        instance = make_imu(tilted(np.full(300, 180.0)))
        instance.m_angularVelocity += 0.01
        align(instance)
        np.testing.assert_allclose(instance.getAcceleration()[0], [0, 0, 9.81], atol=1e-6)
        assert np.linalg.det(instance.m_alignment) == pytest.approx(1)

    def test_missing_gyro_or_acc(self):
        acc = np.tile([0, 0, 9.81], (300, 1))
        with pytest.raises(ValueError, match="gyro"):
            align(imu.Imu(FREQ, acc, None, None))
        with pytest.raises(ValueError, match="acceler"):
            align(imu.Imu(FREQ, np.zeros((300, 3)), np.full((300, 3), 0.1), None))

    def test_unknown_unit(self):
        with pytest.raises(ValueError, match="unit"):
            GravityAlignmentProcedure("rpm")

    def test_calibration_on_another_trial(self):
        static = make_imu(tilted(np.full(300, 25.0)))
        static.m_angularVelocity += 0.01
        instance = make_imu(tilted(np.arange(500) * 0.3))
        align(instance, calibrationImu=static)
        np.testing.assert_allclose(instance.m_alignment, tilted([25.0]).as_matrix()[0], atol=1e-6)

    def test_twice_then_reInit(self):
        instance = make_imu(tilted(swing(offset=25)), motion=True)
        raw = instance.getAcceleration().copy()
        motion = instance.getMotionValues().copy()
        align(instance)
        once = instance.m_alignment.copy()
        align(instance)
        np.testing.assert_allclose(instance.m_alignment, once, atol=1e-6)
        instance.reInit()
        np.testing.assert_allclose(instance.getAcceleration(), raw)
        np.testing.assert_allclose(instance.getMotionValues(), motion, atol=1e-9)
        np.testing.assert_allclose(instance.m_alignment, np.eye(3))


class Test_VerticalAngle:
    def test_static_posture_is_not_zeroed(self):
        angles = swing(offset=10)
        instance = make_imu(tilted(angles), motion=True)
        align(instance)
        np.testing.assert_allclose(vertical_angles(instance)[:, 0], angles, atol=1e-4)

    @pytest.mark.parametrize("heading", [0, 70])
    def test_signed_components(self, heading):
        angles = swing(offset=-15)
        out = vertical_angles(make_imu(tilted(angles, "X", heading), motion=True))
        np.testing.assert_allclose(out[:, 0], np.abs(angles), atol=1e-4)
        np.testing.assert_allclose(out[:, 1], angles, atol=1e-4)
        np.testing.assert_allclose(out[:, 2], 0, atol=1e-4)
        out = vertical_angles(make_imu(tilted(angles, "Y", heading), motion=True))
        np.testing.assert_allclose(out[:, 1], 0, atol=1e-4)
        np.testing.assert_allclose(out[:, 2], angles, atol=1e-4)

    @pytest.mark.parametrize("axis", ["X", "Y", "Z", "-X", "-Y", "-Z"])
    def test_every_longitudinal_axis(self, axis):
        sign = -1 if axis[0] == "-" else 1
        up = sign * np.array(AXES[axis[-1]], float)
        first = AXES[{"X": "Y", "Y": "Z", "Z": "X"}[axis[-1]]]
        upright = Rotation.from_matrix(imuTools.shortestRotation(up, np.array([0, 0, 1.0])))
        angles = swing(amplitude=100)
        rotations = upright * Rotation.from_rotvec(np.outer(angles, first), degrees=True)
        out = vertical_angles(make_imu(rotations, motion=True), axis)
        np.testing.assert_allclose(out[:, 0], angles, atol=1e-4)
        np.testing.assert_allclose(out[:, 1], angles, atol=1e-4)

    @pytest.mark.parametrize("aligned", [False, True])
    @pytest.mark.parametrize("unit", ["deg/s", "rad/s"])
    def test_without_sensor_orientation(self, aligned, unit):
        angles = swing(offset=10)
        instance = make_imu(tilted(angles), unit, bias=np.deg2rad(0.3))
        if aligned:
            align(instance, unit)
        out = vertical_angles(instance, unit=unit)
        assert np.abs(out[:, 0] - angles).max() < 1.0
        assert instance.m_motion == []

    def test_static_phase_in_the_middle(self):
        angles = np.concatenate([np.linspace(60, 0, 300), np.zeros(200), np.linspace(0, 60, 300)])
        out = vertical_angles(make_imu(tilted(angles)))
        assert np.abs(out[:, 0] - angles).max() < 1.0

    def test_inconsistent_sensor_orientation_is_recomputed(self):
        angles = swing(offset=10)
        instance = make_imu(tilted(angles), motion=True)
        for f in instance.m_motion:
            f.setRotation(Rotation.from_euler("X", 50, degrees=True).as_matrix() @ f.getRotation())
        assert np.abs(vertical_angles(instance)[:, 0] - angles).max() < 1.0
        assert np.abs(vertical_angles(instance, orientation="sensor")[:, 0] - angles).max() > 20

    def test_bad_arguments(self):
        with pytest.raises(ValueError, match="axis"):
            VerticalAngleProcedure("W", gyroUnit="deg/s")
        with pytest.raises(ValueError, match="orientation"):
            VerticalAngleProcedure("Z", gyroUnit="deg/s", orientation="magic")
        with pytest.raises(ValueError, match="orientation"):
            vertical_angles(make_imu(tilted(swing())), orientation="sensor")


def test_inertial_motion_procedure():
    angles = swing(offset=10)
    instance = make_imu(tilted(angles))
    proc = imuMotionProcedure.InertialMotionProcedure("deg/s")
    imuFilters.ImuMotionFilter(instance, proc).run()
    imuFilters.ImuMotionFilter(instance, proc).run()
    assert len(instance.m_motion) == len(angles)
    assert np.abs(vertical_angles(instance, orientation="sensor")[:, 0] - angles).max() < 1.0


def test_kinvent_quaternions_agree_with_gyro_and_gravity():
    path = pyCGM2.TEST_DATA_PATH + "LowLevel/IMU/kinvent/KFORCESens20266_F2_27_E6_47_94_0E.csv"
    dataframe = imuSpecificReaders.read_imu_kinventCsv(path)
    instance = imuFilters.ImuReaderFilter(imuReaderProcedures.DataframeProcedure(dataframe, None)).run()

    rotations = Rotation.from_matrix(instance.getMotionValues().reshape(-1, 3, 3))
    omega = np.rad2deg((rotations[:-1].inv() * rotations[1:]).as_rotvec()) * instance.m_freq
    assert np.corrcoef(omega.ravel(), instance.getAngularVelocity()[:-1].ravel())[0, 1] > 0.99

    gravity = rotations.apply(instance.getAcceleration()).mean(axis=0)
    np.testing.assert_allclose(gravity, [0, 0, 1], atol=0.05)
