# triply: design, meshing, simulation and CT analysis of TPMS structures
# Copyright (C) 2026, Empa, Laboratory for High Performance Ceramics (201), Corentin Foucher
# SPDX-License-Identifier: MIT

"""
============================================================================
TPMS_FISCHERKOCHS
Fischer-Koch S TPMS type (FischerKochSModel) and its
create_a_fischer_koch_s() pipeline.
============================================================================

#=====================================================================================================================
0 - (reserved)
1 - FischerKochSModel (class)
2 - FischerKochSModel._implicit_field
2b - FischerKochSModel._implicit_field_at
3 - create_a_fischer_koch_s
#=====================================================================================================================

This is the Fischer-Koch S TPMS type, built on top of TPMSModel (see
tpms_base.py). All the grid validation / field pipeline / meshing / export
logic lives in the base class; this subclass only supplies the Fischer-Koch
S's implicit surface equation.

# =====================================================================================================================
USE EXAMPLE
-----------
>>> model = FischerKochSModel(x, y, z, px, py, pz, thickness)
>>> field = model.compute_density_field()
"""

import numpy as np

# Use relative imports so this module works when used as a package
from .tpms_base import TPMSModel, create_a_tpms


# =====================================================================
# 1) FischerKochSModel
# =====================================================================
class FischerKochSModel(TPMSModel):
    """
    ============================================================================
    1) FISCHERKOCHSMODEL
    Represents a Fischer-Koch S (F-KS) TPMS scalar field defined on a 3D grid.
    ============================================================================

    PARAMETERS
    ----------
    x, y, z : np.ndarray
        Numpy arrays of identical shape describing coordinates for the field.
    px, py, pz : float or np.ndarray
        Periods. Each may be a scalar (most common) or an array with the
        same shape as x/y/z (for per-voxel period variations).
    thickness : float or np.ndarray
        Scalar or array (shape identical to x/y/z) controlling the isosurface
        threshold.

    NOTES
    -----
    - The Fischer-Koch S surface is a classic TPMS with a cyclic combination
      of double-frequency and single-frequency trig terms. Its implicit
      equation is:

          F(x, y, z) = cos(2X)sin(Y)cos(Z) + cos(2Y)sin(Z)cos(X)
                     + cos(2Z)sin(X)cos(Y)

      where X = 2π/px·x, Y = 2π/py·y, Z = 2π/pz·z. The field amplitude range
      is roughly [-1.41, +1.41] (±√2).
    - `load` is inherited from TPMSModel and returns a FischerKochSModel
      instance.

    EXAMPLE
    -------
    >>> model = FischerKochSModel(x, y, z, px, py, pz, thickness)
    >>> field = model.compute_density_field()
    >>> model = FischerKochSModel.load("gyroid_data.npz")
    """

    # Same convention as GyroidModel: compute_density_field() with no mode defaults
    # to "distance".
    DEFAULT_FIELD_MODE = "distance"

    # =====================================================================
    # 2) _implicit_field
    # =====================================================================
    def _implicit_field(self) -> np.ndarray:
        """
        ============================================================================
        2) _IMPLICIT_FIELD
        Fischer-Koch S implicit surface:
            F = cos(2X)sin(Y)cos(Z) + cos(2Y)sin(Z)cos(X) + cos(2Z)sin(X)cos(Y)
        Amplitude range: roughly [-√2, +√2].
        ============================================================================

        RETURNS
        -------
        implicit_field : np.ndarray
            F(x, y, z), same shape as self.x.
        """
        return self._implicit_field_at(self.x, self.y, self.z)

    # =====================================================================
    # 2b) _implicit_field_at
    # =====================================================================
    def _implicit_field_at(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """
        ============================================================================
        2b) _IMPLICIT_FIELD_AT
        Fischer-Koch S implicit surface:
            F = cos(2X)sin(Y)cos(Z) + cos(2Y)sin(Z)cos(X) + cos(2Z)sin(X)cos(Y)
        Amplitude range: roughly [-√2, +√2].
        px, py, pz are read with _value_at(): a function set with
        set_point_function() if any, else self.px / self.py / self.pz.
        Phase mode (see TPMSModel.set_phase_mode):
          - "classical": X = 2π/px·x, Y = 2π/py·y, Z = 2π/pz·z (periods)
          - "direct":    X = 2π·px,   Y = 2π·py,   Z = 2π·pz   (phase fields,
            in cycles, same shape as x/y/z)
          - "improved":  X = 2π·∫dx/px (periods, integrated along each axis
            from the grid centre, see TPMSModel._improved_phase)
        ============================================================================

        PARAMETERS
        ----------
        x, y, z : np.ndarray
            Positions where F is evaluated, any shape (all three the same).

        RETURNS
        -------
        implicit_field : np.ndarray
            F(x, y, z), same shape as x.
        """
        # Periods at these points: from set_point_function() if one was set,
        # else the stored self.px / self.py / self.pz (constant, or array on the grid)
        px = self._value_at("px", self.px, x, y, z)
        py = self._value_at("py", self.py, x, y, z)
        pz = self._value_at("pz", self.pz, x, y, z)

        # Phases X, Y, Z: classical (from periods) or direct (px/py/pz are phase fields, in cycles)
        mode = getattr(self, "phase_mode", self.PHASE_MODE)
        if mode == "classical":
            X = (2 * np.pi / px) * x
            Y = (2 * np.pi / py) * y
            Z = (2 * np.pi / pz) * z
        elif mode == "direct":
            self._check_direct_phase_shapes(px, py, pz, x)
            X = 2 * np.pi * px
            Y = 2 * np.pi * py
            Z = 2 * np.pi * pz
        elif mode == "improved":
            X = 2 * np.pi * self._improved_phase("px", x, y, z)
            Y = 2 * np.pi * self._improved_phase("py", x, y, z)
            Z = 2 * np.pi * self._improved_phase("pz", x, y, z)
        else:
            raise ValueError(f"Unknown mode '{mode}'. Valid modes are {self.PHASE_MODES}.")
        return (
            np.cos(2 * X) * np.sin(Y) * np.cos(Z)
            + np.cos(2 * Y) * np.sin(Z) * np.cos(X)
            + np.cos(2 * Z) * np.sin(X) * np.cos(Y)
        )


# =====================================================================
# 3) create_a_fischer_koch_s
# =====================================================================
def create_a_fischer_koch_s(x: np.ndarray,
                            y: np.ndarray,
                            z: np.ndarray,
                            px: np.ndarray,
                            py: np.ndarray,
                            pz: np.ndarray,
                            t: np.ndarray,
                            save_path: str,
                            baseplate_thickness: float = 0.0,
                            step_size: int = 2,
                            simplification_factor=0.9,
                            field_mode: str = "distance"):
    """
    ============================================================================
    3) CREATE_A_FISCHER_KOCH_S
    Convenience function to create a Fischer-Koch S model, compute the field,
    generate and simplify the mesh, and save results. Thin wrapper around
    tpms_base.create_a_tpms(FischerKochSModel, ...).
    ============================================================================

    PARAMETERS
    ----------
    x, y, z : np.ndarray
        Coordinate grids (3D arrays of identical shape).
    px, py, pz : np.ndarray
        Periods (scalars or arrays matching x/y/z shape).
    t : np.ndarray
        Thickness parameter (scalar or array matching x/y/z shape).
    save_path : str
        Base path for saving the .stl mesh and HTML preview (without extension).
    baseplate_thickness : float, optional
        Thickness of the baseplates to add. 0 = none (default).
    step_size : int, optional
        Marching cubes step size (higher = faster but less detailed mesh, default = 2).
    simplification_factor : float, optional
        Target fraction of faces to keep during simplification (0.5 = keep
        50% of faces), or target number of faces if >1 (e.g. 10000). Default = 0.9.
    field_mode : str, optional
        Field computation mode passed to FischerKochSModel.compute_density_field
        (default = "distance").

    RETURNS
    -------
    success : bool
        True if a valid mesh was generated and exported, False otherwise.
    """
    return create_a_tpms(
        FischerKochSModel,
        x, y, z, px, py, pz, t,
        save_path,
        baseplate_thickness=baseplate_thickness,
        step_size=step_size,
        simplification_factor=simplification_factor,
        field_mode=field_mode,
    )
