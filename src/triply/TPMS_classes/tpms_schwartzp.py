# triply: design, meshing, simulation and CT analysis of TPMS structures
# Copyright (C) 2026, Empa, Laboratory for High Performance Ceramics (201), Corentin Foucher
# SPDX-License-Identifier: MIT

"""
============================================================================
TPMS_SCHWARTZP
Schwartz P TPMS type (SchwartzPModel) and its create_a_schwartz_p()
pipeline.
============================================================================

#=====================================================================================================================
0 - (reserved)
1 - SchwartzPModel (class)
2 - SchwartzPModel._implicit_field
2b - SchwartzPModel._implicit_field_at
3 - create_a_schwartz_p
#=====================================================================================================================

This is the Schwartz P TPMS type, refactored on top of TPMSModel (see
tpms_base.py). All the grid validation / field pipeline / meshing / export
logic lives in the base class; this subclass only supplies the Schwartz P's
implicit surface equation.

# =====================================================================================================================
USE EXAMPLE
-----------
>>> model = SchwartzPModel(x, y, z, px, py, pz, thickness)
>>> field = model.compute_density_field()
"""

import numpy as np

# Use relative imports so this module works when used as a package
from .tpms_base import TPMSModel, create_a_tpms


# =====================================================================
# 1) SchwartzPModel
# =====================================================================
class SchwartzPModel(TPMSModel):
    """
    ============================================================================
    1) SCHWARTZPMODEL
    Represents a Schwartz P (Primitive) TPMS scalar field defined on a 3D grid.
    ============================================================================

    PARAMETERS
    ----------
    x, y, z : np.ndarray
        Numpy arrays of identical shape describing coordinates for the field.
    px, py, pz : float or np.ndarray
        Periods (mm). Each may be a scalar (most common) or an array with the
        same shape as x/y/z (for per-voxel period variations).
    thickness : float or np.ndarray
        Scalar or array (shape identical to x/y/z) controlling the isosurface
        threshold.

    NOTES
    -----
    - The Schwartz P surface is one of the simplest triply-periodic minimal
      surfaces. Its implicit equation is:

          F(x, y, z) = cos(2π/px · x) + cos(2π/py · y) + cos(2π/pz · z) = 0

      The field amplitude range is [-3, +3] (each cosine term spans [-1, 1]).
      Because of its cubic symmetry and mirror symmetry (unlike the gyroid),
      it is easy to tile and has well-characterised mechanical properties.
    - `load` is inherited from TPMSModel and returns a SchwartzPModel instance.

    EXAMPLE
    -------
    >>> model = SchwartzPModel(x, y, z, px, py, pz, thickness)
    >>> field = model.compute_density_field()
    >>> model = SchwartzPModel.load("gyroid_data.npz")
    """

    # Matches the original SchwartzP.py behavior: compute_density_field() with no
    # mode defaults to "band" (renamed from "abs").
    DEFAULT_FIELD_MODE = "band"

    # =====================================================================
    # 2) _implicit_field
    # =====================================================================
    def _implicit_field(self) -> np.ndarray:
        """
        ============================================================================
        2) _IMPLICIT_FIELD
        Schwartz P implicit surface:
            F = cos(2π/px·x) + cos(2π/py·y) + cos(2π/pz·z)
        Amplitude range: [-3, +3] (three cosine terms each in [-1, 1]).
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
        Schwartz P implicit surface:
            F = cos(2π/px·x) + cos(2π/py·y) + cos(2π/pz·z)
        Amplitude range: [-3, +3] (three cosine terms each in [-1, 1]).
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
            np.cos(X)
            + np.cos(Y)
            + np.cos(Z)
        )


# =====================================================================
# 3) create_a_schwartz_p
# =====================================================================
def create_a_schwartz_p(x: np.ndarray,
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
    3) CREATE_A_SCHWARTZ_P
    Convenience function to create a Schwartz P model, compute the field,
    generate and simplify the mesh, and save results. Thin wrapper around
    tpms_base.create_a_tpms(SchwartzPModel, ...).
    ============================================================================

    PARAMETERS
    ----------
    x, y, z : np.ndarray
        Coordinate grids (3D arrays of identical shape).
    px, py, pz : np.ndarray
        Periods in mm (scalars or arrays matching x/y/z shape).
    t : np.ndarray
        Thickness parameter (scalar or array matching x/y/z shape). In
        'distance' mode this is a physical wall thickness in mm. In 'abs'
        mode this is a dimensionless threshold on |F| (range 0-3).
    save_path : str
        Base path for saving the .stl mesh and HTML preview (without extension).
    baseplate_thickness : float, optional
        Thickness of the baseplates to add at ±Z. 0 = none (default).
    step_size : int, optional
        Marching cubes step size (higher = faster but less detailed mesh,
        default = 2).
    simplification_factor : float, optional
        Target fraction of faces to keep during simplification (0.5 = keep
        50% of faces), or target number of faces if >1 (e.g. 10000). Default = 0.9.
    field_mode : str, optional
        One of 'distance' (recommended, default), 'abs', 'signed', or
        'distance_fast'.

    RETURNS
    -------
    success : bool
        True if a valid mesh was generated and exported, False otherwise.
    """
    return create_a_tpms(
        SchwartzPModel,
        x, y, z, px, py, pz, t,
        save_path,
        baseplate_thickness=baseplate_thickness,
        step_size=step_size,
        simplification_factor=simplification_factor,
        field_mode=field_mode,
    )
