"""Shared constants. World frame: metres, Z up, +Y = downhill, +X = the skier's right when facing downhill.
The ridge lip where the run starts is the origin (0, 0, 0)."""
import math
import os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ASSETS = os.path.join(ROOT, "assets")
RENDERS = os.path.join(ROOT, "renders")
OUT = os.path.join(ROOT, "out")

FPS = 30
W, H = 1920, 1080

# --- Lens -----------------------------------------------------------------------------------------
# Action-camera ultra-wide: r = F * tan(K * theta) / K. K = 1 is rectilinear, K = 0.5 stereographic.
LENS_K = 0.70
LENS_F = 585.0           # pixels per radian in the centre of a 1920 px wide frame (140 x 94 degrees)

# --- Sun ------------------------------------------------------------------------------------------
SUN_EL = math.radians(23.0)     # late-December midday in interior British Columbia, lifted a little
SUN_AZ = math.radians(70.0)     # from +Y (downhill) towards +X (right)
SUN_DIR = np.array([math.cos(SUN_EL) * math.sin(SUN_AZ),
                    math.cos(SUN_EL) * math.cos(SUN_AZ),
                    math.sin(SUN_EL)])          # unit vector pointing AT the sun
ALTITUDE = 2250.0


def lens_theta(r_px, width=W):
    """Angle from the optical axis (radians) for an image radius in pixels."""
    f = LENS_F * width / 1920.0
    return np.arctan(LENS_K * np.asarray(r_px, dtype=np.float64) / f) / LENS_K


def lens_radius(theta, width=W):
    f = LENS_F * width / 1920.0
    return f * np.tan(LENS_K * np.asarray(theta, dtype=np.float64)) / LENS_K


def lens_poly(sensor_mm=36.0):
    """Coefficients (k1..k4) of theta(r_mm) for Cycles' FISHEYE_LENS_POLYNOMIAL camera."""
    rmax_px = math.hypot(W / 2, H / 2) * 1.02
    r = np.linspace(0.0, rmax_px, 4000)
    th = lens_theta(r)
    r_mm = r * sensor_mm / W
    A = np.stack([r_mm, r_mm ** 2, r_mm ** 3, r_mm ** 4], axis=1)
    k, *_ = np.linalg.lstsq(A, th, rcond=None)
    err = np.abs(A @ k - th).max()
    return k, err


def lens_theta_poly(r_px, width=W, sensor_mm=36.0):
    """Exactly what Cycles traces (the fitted polynomial), used by the compositor so layers line up."""
    k, _ = lens_poly(sensor_mm)
    r_mm = np.asarray(r_px, dtype=np.float64) * sensor_mm / width
    return r_mm * (k[0] + r_mm * (k[1] + r_mm * (k[2] + r_mm * k[3])))


if __name__ == "__main__":
    k, e = lens_poly()
    print("poly", k, "max err deg", math.degrees(e), "= px", e * LENS_F)
    print("HFOV", 2 * math.degrees(lens_theta(W / 2)), "VFOV", 2 * math.degrees(lens_theta(H / 2)),
          "DFOV", 2 * math.degrees(lens_theta(math.hypot(W / 2, H / 2))))
