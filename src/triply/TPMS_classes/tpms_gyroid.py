# triply: design, meshing, simulation and CT analysis of TPMS structures
# Copyright (C) 2026, Empa, Laboratory for High Performance Ceramics (201), Corentin Foucher
# SPDX-License-Identifier: MIT

"""
============================================================================
TPMS_GYROID
Gyroid TPMS type (GyroidModel) and its create_a_gyroid() pipeline.
============================================================================

#=====================================================================================================================
0 - (reserved)
1 - GyroidModel (class)
2 - GyroidModel._implicit_field
2b - GyroidModel._implicit_field_at
3 - create_a_gyroid
#=====================================================================================================================

This is the gyroid TPMS type, refactored on top of TPMSModel (see
tpms_base.py). All the grid validation / field pipeline / meshing / export
logic lives in the base class; this subclass only supplies the gyroid's
implicit surface equation.

# =====================================================================================================================
USE EXAMPLE
-----------
>>> model = GyroidModel(x, y, z, px, py, pz, thickness)
>>> field = model.compute_density_field()
"""

import numpy as np

# Use relative imports so this module works when used as a package
from .tpms_base import TPMSModel, create_a_tpms


# =====================================================================
# 1) GyroidModel
# =====================================================================
class GyroidModel(TPMSModel):
    """
    ============================================================================
    1) GYROIDMODEL
    Represents a gyroid scalar field defined on a 3D grid.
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
    - Implicit equation:
          F(x, y, z) = sin(2π/px·x)·cos(2π/py·y) + sin(2π/py·y)·cos(2π/pz·z)
                     + sin(2π/pz·z)·cos(2π/px·x)
      The field amplitude range is roughly [-2, +2].
    - `load` is inherited from TPMSModel and returns a GyroidModel instance.

    EXAMPLE
    -------
    >>> model = GyroidModel(x, y, z, px, py, pz, thickness)
    >>> field = model.compute_density_field()
    >>> model = GyroidModel.load("gyroid_data.npz")
    """
    
    # defaults to "distance".
    DEFAULT_FIELD_MODE = "distance"

    # =====================================================================
    # 2) _implicit_field
    # =====================================================================
    def _implicit_field(self) -> np.ndarray:
        """
        ============================================================================
        2) _IMPLICIT_FIELD
        Gyroid implicit surface:
            F = sin(2π/px·x)·cos(2π/py·y) + sin(2π/py·y)·cos(2π/pz·z)
              + sin(2π/pz·z)·cos(2π/px·x)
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
    def _implicit_field_at(self, 
                           x: np.ndarray, 
                           y: np.ndarray, 
                           z: np.ndarray,
                           mode: str = "classical") -> np.ndarray:
        """
        ============================================================================
        2b) _IMPLICIT_FIELD_AT
        Gyroid implicit surface, evaluated at the given points:
            F = sin(2π/px·x)·cos(2π/py·y) + sin(2π/py·y)·cos(2π/pz·z)
              + sin(2π/pz·z)·cos(2π/px·x)
        px, py, pz are read with _value_at(): a function set with
        set_point_function() if any, else self.px / self.py / self.pz.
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
        # Get the periods at these points this method calls it, either  from a point function or from the stored values if the funcion is not defined.
        px = self._value_at("px", self.px, x, y, z)
        py = self._value_at("py", self.py, x, y, z)
        pz = self._value_at("pz", self.pz, x, y, z)

        if mode == "classical":
            return (
                np.sin((2 * np.pi / px) * x) * np.cos((2 * np.pi / py) * y)
                + np.sin((2 * np.pi / py) * y) * np.cos((2 * np.pi / pz) * z)
                + np.sin((2 * np.pi / pz) * z) * np.cos((2 * np.pi / px) * x))
        elif mode == "direct":
            if px.shape != x.shape or py.shape != y.shape or pz.shape != z.shape:
                raise ValueError("Advanced mode requires px, py, pz to have the same shape as x, y, z.")
            return (
                np.sin(2 * np.pi * px) * np.cos(2 * np.pi * py)
                + np.sin(2 * np.pi * py) * np.cos(2 * np.pi * pz)
                + np.sin(2 * np.pi * pz) * np.cos(2 * np.pi * px))
        elif mode == "improved":
            raise NotImplementedError("Improved mode is not implemented yet.")
        else:   
            raise ValueError(f"Unknown mode '{mode}'. Valid modes are 'classical', 'direct', and 'improved'.")

# =====================================================================
# 3) create_a_gyroid
# =====================================================================
def create_a_gyroid(x: np.ndarray,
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
    3) CREATE_A_GYROID
    Convenience function to create a gyroid model, compute the field,
    generate and simplify the mesh, and save results. Thin wrapper around
    tpms_base.create_a_tpms(GyroidModel, ...).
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
        Field computation mode passed to GyroidModel.compute_density_field
        (default = "distance").

    RETURNS
    -------
    success : bool
        True if a valid mesh was generated and exported, False otherwise.
    """
    return create_a_tpms(
        GyroidModel,
        x, y, z, px, py, pz, t,
        save_path,
        baseplate_thickness=baseplate_thickness,
        step_size=step_size,
        simplification_factor=simplification_factor,
        field_mode=field_mode,
    )
