# triply: design, meshing, simulation and CT analysis of TPMS structures
# Copyright (C) 2026, Empa, Laboratory for High Performance Ceramics (201), Corentin Foucher
# SPDX-License-Identifier: MIT

"""
============================================================================
TPMS_BASE
TPMSModel, the base class shared by every TPMS type (field, mesh, export,
checks), and the generic create_a_tpms() pipeline.
============================================================================

#=====================================================================================================================
0 - (reserved)
1 - TPMSModel (class)
2 - TPMSModel.__init__
2b - v (deprecated alias for density_field)
3 - TPMSModel._validate_inputs
4 - TPMSModel._implicit_field
4b - TPMSModel._implicit_field_at
4c - TPMSModel.set_point_function
4d - TPMSModel._value_at
4e - TPMSModel.set_phase_mode
4f - TPMSModel._check_direct_phase_shapes
4g - TPMSModel._improved_phase
5 - TPMSModel.compute_density_field
5b - TPMSModel.density_field_at
5c - TPMSModel.compute_field (deprecated alias of compute_density_field)
6 - TPMSModel.save
7 - TPMSModel.load
8 - TPMSModel.generate_mesh
8b - TPMSModel.generate_mesh_adaptive
9 - TPMSModel.simplify_mesh
10 - TPMSModel.export_stl
11 - TPMSModel.save_mesh_preview
12 - TPMSModel.check_mesh_quality
13 - TPMSModel.keep_largest_connected_component
14 - TPMSModel.add_baseplates
15 - TPMSModel.fix_mesh
16 - TPMSModel.smooth_mesh
17 - create_a_tpms
#=====================================================================================================================

HOW THE TPMS CLASSES WORK
=========================

1. WHAT A MODEL IS
------------------
A TPMSModel turns an equation into a printable mesh, in three stages:

    implicit field F          density field              mesh
    (the TPMS equation)  -->  (positive = solid,    -->  (verts, faces:
    e.g. gyroid:               negative = empty)          the surface where
    sin(X)cos(Y) + ...                                    density = 0)

- The IMPLICIT FIELD F is the bare equation: F = 0 is the minimal surface.
- The DENSITY FIELD decides what is solid, from F and the field mode:
      "band"           : thickness - |F - level|    (a wall around F = level)
      "signed"         : F - level                  (solid where F > level)
      "signed_inverse" : level - F                  (solid where F < level)
      "distance"       : like band, but the wall is thickness wide in real
                         length units (needs the whole grid, see 3.)
- The MESH is the surface density = 0, found by marching cubes.

2. THE BASE CLASS AND THE SUBCLASSES
------------------------------------
TPMSModel (this file) holds everything common to all TPMS types: the field
modes, meshing, simplification, export, previews, baseplates.

A TPMS type (tpms_gyroid.py, tpms_schwartzp.py, ...) is a small subclass
that only provides:
  - _implicit_field_at(x, y, z) : F at ANY points (the equation itself)
  - _implicit_field()           : F on the model's grid, a one-liner calling
                                  _implicit_field_at(self.x, self.y, self.z)
  - DEFAULT_FIELD_MODE          : the field mode used when none is given
Everything else is inherited unchanged.

CustomTPMSModel (tpms_custom.py) is the subclass for a field that is not one
of the built-in equations: it receives F already computed on the grid
(`field`), and optionally as a function of any points (`field_function`).

3. HOW THE FIELD IS COMPUTED
-----------------------------
There are two entry points, one per meshing path (see 4.), and both end in
the same equation:

        on the whole grid                at any points
        (regular meshing)                (adaptive meshing)
        -----------------                ------------------
        compute_density_field(mode, level)       density_field_at(x, y, z, mode, level)
             |                                  |
        _implicit_field()  ---calls--->  _implicit_field_at(x, y, z)
                                                |
                                         the TPMS equation F

compute_density_field() stores F and the density field in the object of the model
(self.implicit_field, self.density_field); density_field_at() stores
nothing and only returns the values at the points it was given.

4. TWO WAYS TO MESH
-------------------
REGULAR (uniform grid):
    model.compute_density_field(mode, level)   F and the density field on the whole grid
    model.generate_mesh()              marching cubes on that grid
  Memory and time grow with the full grid, even far from the surface.

ADAPTIVE (see adaptive_meshing.py):
    model.generate_mesh_adaptive(number_of_subdivisions, mode, level, ...)
  No compute_density_field(): the field is never computed on the full grid, which is
  the whole point (it saves memory). The model's grid (x, y, z) is the COARSE
  grid: only the cells near the surface are refined, number_of_subdivisions
  times, so the final resolution is the grid spacing / 2**number_of_subdivisions.
  The lattice is always closed at the faces of the box covered by the grid.
  So it only works for modes and parameters that can be computed at any point:
      - modes "band", "signed", "signed_inverse" (NOT "distance", which
        needs the whole grid),
      - parameters that are constants or functions (NOT arrays known only
        on the grid, e.g. imported from a file).
  The grid must be regular and built with np.meshgrid(..., indexing="ij").

5. PARAMETERS: px, py, pz, thickness, level
-------------------------------------------
Each parameter can be defined in three ways:
  - a CONSTANT                      (e.g. thickness = 0.6)
  - an ARRAY on the grid            (e.g. imported from a file)
  - a FUNCTION of position          set with set_point_function(name, f)
The model never reads a parameter directly: it asks _value_at(name, ...)
"what is it at these points?", which answers:
  - a function was set           -> the function, evaluated at the points
  - else a constant              -> the constant
  - else an array on the grid    -> the array, only if the points ARE the
                                    grid (otherwise its values are unknown)
So both paths (grid and any points) always use the same definition.


6. TYPICAL USE
--------------
    # REGULAR meshing: field and marching cubes on the whole grid
    model = GyroidModel(x, y, z, px=10, py=10, pz=10, thickness=0.5)
    model.compute_density_field(mode="band")
    model.generate_mesh(iso_level=0)
    model.export_stl("gyroid_regular.stl")

    # ADAPTIVE meshing: x, y, z is the coarse grid, refined only near the surface
    axis = np.linspace(0, 30, 15)                                   # coarse: 15 points per axis
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    model = GyroidModel(x, y, z, px=10, py=10, pz=10, thickness=0.5)
    model.generate_mesh_adaptive(number_of_subdivisions=3, mode="band")
    model.export_stl("gyroid_adaptive.stl")
"""

from typing import Optional
import numpy as np
from typing import Optional, Tuple, Union

# Use relative imports so this module works when used as a package
from .. import io_ops, mesh_tools, viz, adaptive_meshing
from ..logger import logger

# =====================================================================
# 1) TPMSModel
# =====================================================================
class TPMSModel:
    """
    ============================================================================
    1) TPMSMODEL
    Base class for TPMS scalar field models defined on a 3D grid. Provides
    the shared pipeline: field computation, mesh generation/simplification,
    export, previews, quality checks and baseplates. Subclasses supply only
    the implicit surface equation.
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

    SUBCLASSING
    -----------
    - `_implicit_field(self) -> np.ndarray` : REQUIRED. Return the implicit
      surface function F(x, y, z) evaluated on self.x/self.y/self.z using
      self.px/self.py/self.pz. The zero-isosurface of F is the TPMS surface.
    - `DEFAULT_FIELD_MODE` : class attribute used by compute_density_field() when no
      `mode` is given (default "distance").
    - `PHASE_MODE` : class attribute, default phase mode ("classical"). Each
      subclass's _implicit_field_at() reads the model's phase mode and
      computes its equation accordingly (see set_phase_mode()).

    NOTES
    -----
    - `load` is a classmethod that loads saved parameters and field from disk.
      It returns an instance of whichever class it was called on (so
      `GyroidModel.load(...)` returns a `GyroidModel`, etc.).

    EXAMPLE
    -------
    >>> model = GyroidModel(x, y, z, px, py, pz, thickness)
    >>> field = model.compute_density_field()
    >>> model = GyroidModel.load("gyroid_data.npz")
    """

    #: Default `mode` used by compute_density_field() when none is given. Subclasses
    #: may override this (e.g. a type whose natural default is "band" rather
    #: than "distance").
    DEFAULT_FIELD_MODE: str = "distance"

    #: Default phase mode, used when set_phase_mode() was not called on a model.
    #: "classical": px/py/pz are periods (X = 2π/px·x).
    #: "direct":    px/py/pz are phase fields in cycles (X = 2π·px), same shape as x/y/z.
    #: "improved":  px/py/pz are periods, integrated along their axis from the grid
    #:              centre (X = 2π·∫dx/px), so the local period is exactly px.
    PHASE_MODE: str = "classical"
    PHASE_MODES: tuple = ("classical", "direct", "improved")
    #: Gauss-Legendre points used by "improved" mode to integrate a period given
    #: as a function (set_point_function). 8 is exact to ~1e-13 for smooth gradings.
    PHASE_QUADRATURE_POINTS: int = 8

    # =====================================================================
    # 2) __init__
    # =====================================================================
    def __init__(
        self,
        x: np.ndarray,                              # x,y,z coordinates of the grid. 3D arrays of identical shape.
        y: np.ndarray,
        z: np.ndarray,
        px: Union[float, np.ndarray],               # periods in x,y,z directions. Scalars or arrays matching x/y/z shape.
        py: Union[float, np.ndarray],
        pz: Union[float, np.ndarray],
        thickness: Union[float, np.ndarray],        # thickness parameter. Scalar or array matching x/y/z shape.
        ):
        """
        ============================================================================
        2) __INIT__
        Initializes a TPMS model from coordinate grids and surface parameters.
        ============================================================================

        PARAMETERS
        ----------
        x, y, z : np.ndarray
            3D coordinate arrays of identical shape.
        px, py, pz : float or np.ndarray
            Periods in x, y, z directions. Scalars or arrays matching x/y/z shape.
        thickness : float or np.ndarray
            Thickness parameter. Scalar or array matching x/y/z shape.

        RETURNS
        -------
        None
        """

        # --- needed data to create the object ---
        # Coordinate grids and parameters
        self.x = x
        self.y = y
        self.z = z
        self.px = px
        self.py = py
        self.pz = pz
        self.thickness = thickness

        # Optional functions to define a parameter at ANY points
        # Keys: "px", "py", "pz", "thickness", "level". Set them with set_point_function().
        # A parameter with a function is computed from it; without one, the stored value (above) is used.
        self.point_functions = {}

        # --- optional data to the object ---
        self.implicit_field: Optional[np.ndarray] = None
        # Scalar field (computed by compute_density_field)
        self.density_field: Optional[np.ndarray] = None

        # Mesh data (filled by generate_mesh)
        self.verts: Optional[np.ndarray] = None
        self.faces: Optional[np.ndarray] = None

        self._validate_inputs()

    # =====================================================================
    # 2b) v (deprecated alias for density_field)
    # =====================================================================
    # @property turns a method into something that looks like a plain attribute from the outside but is actually a function call under the hood.
    # I honestly don't understand exactly how it works, but the end is that you can access the method like an attribute, without parentheses, and it will execute the method and return the result.
    # that allows to keep the old interface (model.v) while still using the new attribute (model.density_field) for the future.
    @property
    def v(self) -> Optional[np.ndarray]:
        """Deprecated alias for `density_field`, kept for backward compatibility."""
        return self.density_field

    @v.setter
    def v(self, value: Optional[np.ndarray]) -> None:
        self.density_field = value
    
    # =====================================================================
    # 3) _validate_inputs
    # =====================================================================
    def _validate_inputs(self):
        """
        ============================================================================
        3) _VALIDATE_INPUTS
        Validates shapes/types of inputs.
        ============================================================================

        PARAMETERS
        ----------
        None (operates on self.x, self.y, self.z, self.px, self.py, self.pz,
        self.thickness)

        RETURNS
        -------
        None

        NOTES
        -----
        - x, y, z must be numpy arrays of identical shape.
        - px/py/pz and thickness may be scalars or arrays that match x.shape.
        """
        if not (isinstance(self.x, np.ndarray) and isinstance(self.y, np.ndarray) and isinstance(self.z, np.ndarray)):
            raise TypeError("x, y, z must be numpy arrays.")

        if not (self.x.shape == self.y.shape == self.z.shape):
            raise ValueError("x, y, z must have identical shapes.")

        # helper to validate either scalar or same-shaped array
        def _check_param(name, val):            #note: _ is a convention o show which functions, methods and variables are internal to a class or module
            if np.isscalar(val):
                return
            if not isinstance(val, np.ndarray):
                raise TypeError(f"{name} must be a scalar or numpy array.")
            if val.shape != self.x.shape:
                raise ValueError(f"{name} array must have same shape as x/y/z.")

        _check_param("px", self.px)
        _check_param("py", self.py)
        _check_param("pz", self.pz)
        _check_param("thickness", self.thickness)

    # =====================================================================
    # 4) _implicit_field
    # =====================================================================
    def _implicit_field(self) -> np.ndarray:
        """
        ============================================================================
        4) _IMPLICIT_FIELD
        Must be overridden by every concrete TPMS subclass. Returns the
        implicit surface function F(x, y, z) evaluated on self.x/self.y/self.z
        using the periods self.px/self.py/self.pz. The zero-isosurface of F
        is this TPMS type's minimal surface; compute_density_field() turns F into a
        thresholded scalar field ("band"/"signed"/"signed_inverse"/"distance" modes).
        ============================================================================

        PARAMETERS
        ----------
        None (operates on self.x, self.y, self.z, self.px, self.py, self.pz)

        RETURNS
        -------
        implicit_field : np.ndarray
            F(x, y, z), same shape as self.x.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _implicit_field()."
        )


    # =====================================================================
    # 4b) _implicit_field_at
    # =====================================================================
    def _implicit_field_at(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """
        ============================================================================
        4b) _IMPLICIT_FIELD_AT
        Must be overridden by every concrete TPMS subclass that supports
        adaptive meshing. Returns the implicit surface function F evaluated at
        the given points (any shape), using the periods self.px/self.py/self.pz.
        Same formula as _implicit_field(), which is F at self.x/self.y/self.z.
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
        raise NotImplementedError(
            f"{type(self).__name__} must implement _implicit_field_at()."
        )
    
    # =====================================================================
    # 4c) set_point_function
    # =====================================================================
    def set_point_function(self, name: str, function) -> None:
        """
        ============================================================================
        4c) SET_POINT_FUNCTION
        Reads back what was set with set_point_function(): gives the value of a
        parameter (px, py, pz, thickness or level) at the given points by
        calling the function stored for it. If no function was set for that
        parameter, it falls back to the stored value, so callers can always ask
        "what is the thickness here?" without checking how it was defined.
        ============================================================================

        PARAMETERS
        ----------
        name : str
            Which parameter: "px", "py", "pz", "thickness" or "level".
        function : function
            A Python function, passed WITHOUT parentheses, that takes three
            numpy arrays x, y, z (same shape, any shape) holding positions in
            the same units as the model's grid, and returns the parameter's
            value there (numpy array of the same shape). Same rules as
            CustomTPMSModel's field_function.

        RETURNS
        -------
        None

        EXAMPLE
        -------
        >>> def graded_thickness(x, y, z):
        ...     return 0.3 + 0.05 * x          # thicker walls towards +x
        >>> model.set_point_function("thickness", graded_thickness)
        """
        allowed_names = ("px", "py", "pz", "thickness", "level")
        if name not in allowed_names:
            raise ValueError(f"Unknown parameter {name!r}: must be one of {allowed_names}.")
        self.point_functions[name] = function

    # =====================================================================
    # 4d) _value_at
    # =====================================================================
    def _value_at(self, name: str, value, x: np.ndarray, y: np.ndarray, z: np.ndarray):
        """
        ============================================================================
        4d) _VALUE_AT
        Value of a parameter at the given points:
        1. its point function, if one was set with set_point_function();
        2. otherwise the stored value, if it is a constant;
        3. otherwise (an array known only on the grid, e.g. imported from a
           file) the stored array, but only if the points ARE the grid.
        ============================================================================

        PARAMETERS
        ----------
        name : str
            "px", "py", "pz", "thickness" or "level".
        value : float or np.ndarray
            The parameter as stored (self.px, self.thickness, ...; or the
            level argument).
        x, y, z : np.ndarray
            Points, any shape (all three the same).

        RETURNS
        -------
        value_at_points : float or np.ndarray
            A constant, or an array of the same shape as x.
        """
        # if a function was given: compute the parameter at these points
        point_function = self.point_functions.get(name)
        if point_function is not None:
            return point_function(x, y, z)

        # or if a constant is the same everywhere
        if np.isscalar(value):
            return value

        # or if an array on the grid: only valid at the grid points themselves
        if np.shape(value) == np.shape(x):
            return value
        raise ValueError(f"{name} grid is not the same shape as x: {np.shape(value)} vs {np.shape(x)}. {name}")

    # =====================================================================
    # 4e) set_phase_mode
    # =====================================================================
    def set_phase_mode(self, mode: str) -> None:
        """
        ============================================================================
        4e) SET_PHASE_MODE
        Chooses how px, py, pz are used in the implicit equation, for this
        model only. Without a call, the class default PHASE_MODE is used.
        ============================================================================

        PARAMETERS
        ----------
        mode : str
            - "classical": px/py/pz are periods, X = 2π/px·x.
            - "direct": px/py/pz are phase fields in cycles, X = 2π·px. They
              must be arrays with the same shape as x/y/z (x / P gives the
              classical result for a constant period P).
            - "improved": px/py/pz are periods, like "classical", but
              integrated along their axis from the grid centre
              (X = 2π·∫dx/px), so a varying period gives exactly that local
              period instead of the distortion of x/px (see _improved_phase).

        RETURNS
        -------
        None

        EXAMPLE
        -------
        >>> model = DiamondModel(x, y, z, x / 5.0, y / 5.0, z / 5.0, thickness)
        >>> model.set_phase_mode("direct")
        >>> field = model.compute_density_field()
        """
        if mode not in self.PHASE_MODES:
            raise ValueError(f"Unknown phase mode {mode!r}: must be one of {self.PHASE_MODES}.")
        self.phase_mode = mode

    # =====================================================================
    # 4f) _check_direct_phase_shapes
    # =====================================================================
    def _check_direct_phase_shapes(self, px, py, pz, x: np.ndarray) -> None:
        """
        ============================================================================
        4f) _CHECK_DIRECT_PHASE_SHAPES
        In "direct" mode, px, py, pz are phase fields: they must be arrays
        with the same shape as the points x. Raises ValueError otherwise.
        ============================================================================

        PARAMETERS
        ----------
        px, py, pz : float or np.ndarray
            Phases at the points, as returned by _value_at().
        x : np.ndarray
            The points (x coordinates), any shape.

        RETURNS
        -------
        None
        """
        # np.shape() also works on plain Python floats (which have no .shape)
        if not (np.shape(px) == np.shape(py) == np.shape(pz) == np.shape(x)):
            raise ValueError(
                "Direct mode requires px, py, pz to be arrays with the same shape as x, y, z "
                f"(got px {np.shape(px)}, py {np.shape(py)}, pz {np.shape(pz)}, x {np.shape(x)}).")
    
    # =====================================================================
    # 4g) _improved_phase
    # =====================================================================
    def _improved_phase(self, name: str, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """
        ============================================================================
        4g) _IMPROVED_PHASE
        Phase along one axis for the "improved" mode, in cycles: the number of
        periods counted from the centre of the grid, along this axis only.
            px: phase_x(x, y, z) = ∫ from x_centre to x of ds / px(s, y, z)
        (same for py along y and pz along z). The period obtained along the
        axis is then exactly the period asked: d(phase_x)/dx = 1/px.
        A period that also changes ACROSS its axis still tilts the pattern.
        ============================================================================

        PARAMETERS
        ----------
        name : str
            "px", "py" or "pz". Also selects the axis: x, y or z.
        x, y, z : np.ndarray
            Points, any shape (all three the same).

        RETURNS
        -------
        phase : np.ndarray
            Phase in cycles, same shape as x. 0 at the centre of the grid.

        NOTES
        -----
        How 1/p is integrated depends on how the period was defined:
        - point function: Gauss-Legendre quadrature (PHASE_QUADRATURE_POINTS
          points between the centre and each point). Works at any points, so
          regular and adaptive meshing get the same phase.
        - constant: (x - x_centre) / px, no integration needed.
        - array on the grid: cumulative trapezoidal rule along the axis. Only
          at the grid points, and the grid must be built with indexing="ij".
        """
        axis = ("px", "py", "pz").index(name)
        points = (x, y, z)
        period = getattr(self, name)
        point_function = self.point_functions.get(name)

        # centre of the model's grid along this axis: where the phase is 0
        grid = (self.x, self.y, self.z)[axis]
        centre = 0.5 * (float(grid.min()) + float(grid.max()))

        def _check_positive(values):
            # "not (> 0)" also catches NaN
            if not np.all(np.asarray(values) > 0):
                raise ValueError(f"Improved mode: {name} must be > 0 everywhere.")

        # 1. function of position: integrate from the centre to each point
        if point_function is not None:
            nodes, weights = np.polynomial.legendre.leggauss(self.PHASE_QUADRATURE_POINTS)
            distance = points[axis] - centre
            mean_inverse = np.zeros(np.shape(x))
            for node, weight in zip(nodes, weights):
                # position of this quadrature point, between the centre and each point
                position = list(points)
                position[axis] = centre + 0.5 * (node + 1.0) * distance
                values = point_function(*position)
                _check_positive(values)
                mean_inverse += 0.5 * weight / values
            return distance * mean_inverse

        _check_positive(period)

        # 2. constant: the integral is a simple division
        if np.isscalar(period):
            return (points[axis] - centre) / period

        # 3. array on the grid: only valid at the grid points themselves
        for point, own in zip(points, (self.x, self.y, self.z)):
            if point is not own and not np.array_equal(point, own):
                raise ValueError(f"{name} is an array known only on the grid: the improved mode cannot "
                                 "compute it at other points. Use set_point_function() instead.")

        # coordinates along the axis, taken on one line of the grid
        line = [0] * grid.ndim
        line[axis] = slice(None)
        coordinate = grid[tuple(line)]
        steps = np.diff(coordinate)
        if steps.size == 0 or not np.all(steps > 0):
            raise ValueError('Improved mode: the grid must be increasing and built with indexing="ij".')

        # trapezoidal rule: mean of 1/p over each step, times the step, then running sum
        inverse = np.moveaxis(1.0 / period, axis, -1)
        phase = np.zeros(inverse.shape)
        np.cumsum(0.5 * (inverse[..., 1:] + inverse[..., :-1]) * steps, axis=-1, out=phase[..., 1:])

        # phase = 0 at the centre, which falls between two voxels if their number is even
        right = int(np.clip(np.searchsorted(coordinate, centre), 1, coordinate.size - 1))
        fraction = (centre - coordinate[right - 1]) / steps[right - 1]
        phase -= (1 - fraction) * phase[..., right - 1:right] + fraction * phase[..., right:right + 1]
        return np.moveaxis(phase, -1, axis)
    
    # =====================================================================
    # 4h) optimize_phase
    # =====================================================================
    def optimize_phase(self,
                       orthogonality_weight: float = 1.0,
                       alignment_weight: float = 1.0,
                       smoothness_weight: float = 1.0,
                       max_iterations: int = 200,
                       tolerance: float = 1e-10) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """
        ============================================================================
        4h) OPTIMIZE_PHASE
        Phase fields (in cycles) whose local period 1/|∇φ| matches px, py, pz
        as closely as possible while keeping the cells undistorted. Starts from
        the "improved" phase (_improved_phase) and minimizes, with L-BFGS, the
        mean over the grid of:
            E = Σ_s log²(p_s·|∇φ_s|)              period
              + λ Σ_{s<t} cos²(∇φ_s, ∇φ_t)        90° between the three fields
              + μ Σ_s sin²(∇φ_s, e_s)             each field along its own axis
              + ν Σ_s Σ_a (p_s·h_a·∂²φ_s/∂a²)²     no voxel-scale noise
        The result is meant for the "direct" phase mode.
        ============================================================================

        PARAMETERS
        ----------
        orthogonality_weight : float, optional
            λ. How strongly the three fields must cross at 90°. Default 1.0.
        alignment_weight : float, optional
            μ. How strongly ∇φx stays along x (and y, z). 0 lets the cells
            rotate freely. Default 1.0.
        smoothness_weight : float, optional
            ν. Penalizes the jump between the forward and backward differences
            of φ (p·h·∂²φ/∂a², h the grid step). Central differences cannot see
            a voxel-scale zigzag of φ, so without this term the optimizer fills
            φ with noise that shows in the gyroid. Default 1.0.
        max_iterations : int, optional
            L-BFGS iterations. Default 200.
        tolerance : float, optional
            Stops when E decreases by less than this (relative). Default 1e-10.

        RETURNS
        -------
        phase_x, phase_y, phase_z : np.ndarray
            Optimized phases in cycles, same shape as x.
        info : dict
            "start" and "end": the terms of E (period, orthogonality,
            alignment, smoothness) before and after, unweighted; "iterations"; "message".

        NOTES
        -----
        - Grid only: x, y, z must be a uniform grid built with indexing="ij",
          at least 3 points per axis.
        - ∇φ uses the same central differences as np.gradient.
        - Memory: about 20 arrays of the grid's size (float64).

        EXAMPLE
        -------
        >>> model = GyroidModel(x, y, z, px, py, pz, thickness)
        >>> phase_x, phase_y, phase_z, info = model.optimize_phase()
        >>> optimized = GyroidModel(x, y, z, phase_x, phase_y, phase_z, thickness)
        >>> optimized.set_phase_mode("direct")
        """
        from scipy.optimize import minimize

        shape = self.x.shape
        voxels = self.x.size
        lam = orthogonality_weight
        mu = alignment_weight
        nu = smoothness_weight

        # 1. grid steps (uniform, indexing="ij")
        steps = []
        for coordinate in (self.x[:, 0, 0], self.y[0, :, 0], self.z[0, 0, :]):
            step = np.diff(coordinate)
            if step.size < 2 or not np.allclose(step, step[0]) or step[0] <= 0:
                raise ValueError('optimize_phase: the grid must be uniform, increasing, built with '
                                 'indexing="ij", with at least 3 points per axis.')
            steps.append(float(step[0]))

        # 2. target periods on the grid, and the starting phase
        periods = np.empty((3,) + shape)
        start = np.empty((3,) + shape)
        for s, name in enumerate(("px", "py", "pz")):
            periods[s, :, :, :] = self._value_at(name, getattr(self, name), self.x, self.y, self.z)
            start[s, :, :, :] = self._improved_phase(name, self.x, self.y, self.z)

        def _derivative(field, axis):
            # ∂field/∂axis, central inside, one-sided on the faces (as np.gradient)
            f = np.moveaxis(field, axis, 0)
            d = np.empty_like(f)
            d[1:-1, :, :] = (f[2:, :, :] - f[:-2, :, :]) / (2 * steps[axis])
            d[0, :, :] = (f[1, :, :] - f[0, :, :]) / steps[axis]
            d[-1, :, :] = (f[-1, :, :] - f[-2, :, :]) / steps[axis]
            return np.moveaxis(d, 0, axis)

        def _derivative_transpose(adjoint, axis):
            # transpose of _derivative: brings dE/d(∂φ/∂axis) back onto φ
            a = np.moveaxis(adjoint, axis, 0)
            out = np.zeros_like(a)
            out[2:, :, :] += a[1:-1, :, :] / (2 * steps[axis])
            out[:-2, :, :] -= a[1:-1, :, :] / (2 * steps[axis])
            out[1, :, :] += a[0, :, :] / steps[axis]
            out[0, :, :] -= a[0, :, :] / steps[axis]
            out[-1, :, :] += a[-1, :, :] / steps[axis]
            out[-2, :, :] -= a[-1, :, :] / steps[axis]
            return np.moveaxis(out, 0, axis)

        def _second_difference(field, axis):
            # h·∂²field/∂axis² on the interior points (3-point stencil)
            f = np.moveaxis(field, axis, 0)
            return np.moveaxis((f[2:, :, :] - 2.0 * f[1:-1, :, :] + f[:-2, :, :]) / steps[axis], 0, axis)

        def _second_difference_transpose(adjoint, axis):
            # transpose of _second_difference
            a = np.moveaxis(adjoint, axis, 0) / steps[axis]
            out = np.zeros((a.shape[0] + 2,) + a.shape[1:])
            out[2:, :, :] += a
            out[1:-1, :, :] -= 2.0 * a
            out[:-2, :, :] += a
            return np.moveaxis(out, 0, axis)

        def _interior(field, axis):
            # field without its first and last layer along axis
            f = np.moveaxis(field, axis, 0)
            return np.moveaxis(f[1:-1, :, :], 0, axis)

        def _energy(flat, with_gradient=True):
            phases = flat.reshape((3,) + shape)

            # grad[s, a] = ∂φ_s/∂a
            grad = np.empty((3, 3) + shape)
            for s in range(3):
                for a in range(3):
                    grad[s, a, :, :, :] = _derivative(phases[s, :, :, :], a)
            norm2 = np.sum(grad ** 2, axis=1) + 1e-30
            norm = np.sqrt(norm2)
            d_grad = np.zeros_like(grad)

            # period: log²(p·|∇φ|), so twice and half the period cost the same,
            # and a vanishing gradient (infinite period) costs infinitely much
            residual = np.log(periods * norm)
            e_period = float(np.sum(residual ** 2))
            d_grad += (2.0 * residual / norm2)[:, np.newaxis, :, :, :] * grad

            # orthogonality: cos²(∇φ_s, ∇φ_t)
            e_orthogonal = 0.0
            for s, t in ((0, 1), (0, 2), (1, 2)):
                dot = np.sum(grad[s, :, :, :, :] * grad[t, :, :, :, :], axis=0)
                inverse = 1.0 / (norm2[s, :, :, :] * norm2[t, :, :, :])
                cos2 = dot ** 2 * inverse
                e_orthogonal += float(np.sum(cos2))
                d_grad[s, :, :, :, :] += lam * (2.0 * dot * inverse * grad[t, :, :, :, :]
                                                - 2.0 * cos2 / norm2[s, :, :, :] * grad[s, :, :, :, :])
                d_grad[t, :, :, :, :] += lam * (2.0 * dot * inverse * grad[s, :, :, :, :]
                                                - 2.0 * cos2 / norm2[t, :, :, :] * grad[t, :, :, :, :])

            # alignment: sin²(∇φ_s, e_s) = 1 - (∂φ_s/∂s)² / |∇φ_s|²
            e_alignment = 0.0
            for s in range(3):
                own = grad[s, s, :, :, :]
                e_alignment += float(np.sum(1.0 - own ** 2 / norm2[s, :, :, :]))
                d_grad[s, :, :, :, :] += mu * 2.0 * own ** 2 / norm2[s, :, :, :] ** 2 * grad[s, :, :, :, :]
                d_grad[s, s, :, :, :] -= mu * 2.0 * own / norm2[s, :, :, :]

            # smoothness: (p·h·∂²φ/∂a²)², on the interior points
            e_smooth = 0.0
            d_phases = np.zeros((3,) + shape)
            for s in range(3):
                for a in range(3):
                    period = _interior(periods[s, :, :, :], a)
                    jump = period * _second_difference(phases[s, :, :, :], a)
                    e_smooth += float(np.sum(jump ** 2))
                    if with_gradient:
                        d_phases[s, :, :, :] += nu * _second_difference_transpose(2.0 * jump * period, a)

            terms = {"period": e_period / voxels,
                     "orthogonality": e_orthogonal / voxels,
                     "alignment": e_alignment / voxels,
                     "smoothness": e_smooth / voxels}
            total = (terms["period"] + lam * terms["orthogonality"]
                     + mu * terms["alignment"] + nu * terms["smoothness"])
            if not with_gradient:
                return total, terms

            # back from ∇φ to φ
            for s in range(3):
                for a in range(3):
                    d_phases[s, :, :, :] += _derivative_transpose(d_grad[s, a, :, :, :], a)
            return total, d_phases.ravel() / voxels

        # 3. minimize
        start_total, start_terms = _energy(start.ravel(), with_gradient=False)
        result = minimize(_energy, start.ravel(), jac=True, method="L-BFGS-B",
                          options={"maxiter": max_iterations, "ftol": tolerance, "gtol": 0.0})
        _, end_terms = _energy(result.x, with_gradient=False)
        logger.info(f"optimize_phase: E {start_total:.3e} -> {result.fun:.3e} "
                    f"in {result.nit} iterations ({result.message})")

        phases = result.x.reshape((3,) + shape)
        info = {"start": start_terms, "end": end_terms,
                "iterations": int(result.nit), "message": str(result.message)}
        return phases[0, :, :, :], phases[1, :, :, :], phases[2, :, :, :], info



    # =====================================================================
    # 5) compute_density_field
    # =====================================================================
    def compute_density_field(self,
                      mode: Optional[str] = None,
                      level: Union[float, np.ndarray] = 0.0,
                      binary_output: bool = False) -> np.ndarray:
        """
        ============================================================================
        5) COMPUTE_DENSITY_FIELD
        Computes the density field (>0 in the solid, <0 in the empty) from this
        subclass's implicit surface F (see _implicit_field). Stores
        self.implicit_field and self.density_field, and returns the latter.
        ============================================================================

        PARAMETERS
        ----------
        mode : str, optional
            With F = implicit_field, t = thickness, L = level (t and L read
            with _value_at: scalars, arrays or point functions), the density
            field is:
            - None (default): this class's DEFAULT_FIELD_MODE.
            - "band": t - |F - L|. Wall around the F == L surface; t is in
              F-value units, not physical units.
            - "signed": F - L. Solid on the F > L side; t not used.
            - "signed_inverse": L - F. Solid on the F < L side; t not used.
            - "distance": t/2 - |d|, d = signed distance (physical units) to
              the F == L surface, by fast marching (scikit-fmm) on F - L.
              Wall of physical thickness t.
            - "distance_fast": same, with d ~= (F - L) / |grad F| (first
              order). Accurate when t/2 is small compared with the surface's
              radius of curvature.

        level : float or np.ndarray, optional
            L, defining the reference surface F == L. Scalar or array of
            x's shape. Default 0.0.

        binary_output : bool, optional
            False (default): the continuous field above.
            True: +1 where the field is >= 0, -1 elsewhere.

        RETURNS
        -------
        density_field : np.ndarray
            Same shape as x; continuous, or +1/-1 if binary_output.

        RAISES
        ------
        RuntimeError
            If scikit-fmm is not available ("distance").
        ValueError
            If mode is not one of the five modes above.

        NOTES
        -----
        Mesh the continuous field: marching cubes interpolates between
        voxels, so a +1/-1 field gives a staircase surface.
        """
        if mode is None:
            mode = self.DEFAULT_FIELD_MODE
        
        # Get the periods at these points this method calls it, either  from a point function or from the stored values if the funcion is not defined.
        thickness = self._value_at("thickness", self.thickness, self.x, self.y, self.z)
        level = self._value_at("level", level, self.x, self.y, self.z)
        self.implicit_field = self._implicit_field()

        if mode == "band":
            # thickness interpreted in implicit_field-value units (supports scalar or per-voxel thickness)
            logger.info(f"Computing band field")
            self.density_field = thickness - np.abs(self.implicit_field - level)
            if binary_output:
                self.density_field[self.density_field < 0] = -1
                self.density_field[self.density_field >= 0] = 1
            return self.density_field

        if mode == "signed":
            # level-set network relative to the provided level
            logger.info(f"Computing signed field (level={level})")
            self.density_field = self.implicit_field - level
            if binary_output:
                self.density_field[self.density_field < 0] = -1
                self.density_field[self.density_field >= 0] = 1
            return self.density_field

        if mode == "signed_inverse":
            # complement of "signed": solid on the other side of the same level surface
            logger.info(f"Computing signed_inverse field (level={level})")
            self.density_field = level - self.implicit_field
            if binary_output:
                self.density_field[self.density_field < 0] = -1
                self.density_field[self.density_field >= 0] = 1
            return self.density_field

        if mode in ("distance", "distance_fast"):
            # requires scipy
            logger.info(f"Computing distance field (level={level})")
            # Auto-compute actual voxel spacing from the coordinate grids
            dx = float(self.x[1, 0, 0] - self.x[0, 0, 0]) if self.x.shape[0] > 1 else 1.0
            dy = float(self.y[0, 1, 0] - self.y[0, 0, 0]) if self.y.shape[1] > 1 else 1.0
            dz = float(self.z[0, 0, 1] - self.z[0, 0, 0]) if self.z.shape[2] > 1 else 1.0
            spacing = (dx, dy, dz)
            try:
                from scipy.ndimage import distance_transform_edt, distance_transform_cdt
            except Exception as e:
                raise RuntimeError("distance mode requires scipy.ndimage.distance_transform_edt") from e

            # binary solid from level-set (classical TPMS surface at implicit_field == level)
            # first create binary mask of solid region, the surface of interest is at the intersection of the two regions
            binary = (self.implicit_field > level)

            # distance_transform_edt supports a 'sampling' parameter for anisotropic voxels
            # second, compute in the solid part, the distance of every voxel to the nearest zero (empty part)
            if mode == "distance":
                dist_out = distance_transform_edt(~binary, sampling=spacing)
                # third, do the same, but inverting the regions
                dist_in = distance_transform_edt(binary, sampling=spacing)
            else:
                logger.warning("Using FAST distance transform does not work for anisotropic voxels.")
                # for a faster but less accurate approximation, compute the distance in the binary mask without inverting it
                dist_out = distance_transform_cdt(~binary, metric="taxicab")
                # third, do the same, but inverting the regions
                dist_in = distance_transform_cdt(binary, metric="taxicab")

            # distance: now the matrx shows the distance to the surface
            dist = dist_out + dist_in

            # actual distance to the surface need to be half the total distance
            half_t = thickness / 2.0

            #crate a mask of the voxel the are below the max distance
            mask = dist < half_t

            # final field: positive inside the desired wall band, zero outside
            if binary_output:
                self.density_field = np.zeros_like(dist) - 1
                self.density_field[mask] = 1
            else:
                self.density_field = half_t - dist
                # add a blur to smooth the edges of the wall band, using a gaussian filter
                #from scipy.ndimage import gaussian_filter
                #self.density_field = gaussian_filter(self.density_field, sigma=1)
            #logger.info("Max: %s, Min: %s", self.density_field.max(), self.density_field.min())
            return self.density_field

        raise ValueError("mode must be one of: 'band', 'signed', 'signed_inverse', 'distance', 'distance_fast'.")


    # =====================================================================
    # 5b) density_field_at
    # =====================================================================
    def density_field_at(self,
                         x: np.ndarray,
                         y: np.ndarray,
                         z: np.ndarray,
                         mode: Optional[str] = None,
                         level: float = 0.0) -> np.ndarray:
        """
        ============================================================================
        5b) DENSITY_FIELD_AT
        Same density field as compute_density_field(), but evaluated at any given
        points instead of on the model's grid. Only the modes that need
        nothing but the point itself are available: "band", "signed" and
        "signed_inverse". Nothing is stored on the model.
        ============================================================================

        PARAMETERS
        ----------
        x, y, z : np.ndarray
            Positions where the field is evaluated, any shape (all three the same).
        mode : str, optional
            "band", "signed" or "signed_inverse" (see compute_density_field). None uses
            this class's DEFAULT_FIELD_MODE, which must then be one of those three.
        level : float, optional
            Reference implicit_field value, as in compute_density_field (default 0.0).

        RETURNS
        -------
        density_field : np.ndarray
            Positive (solid) / negative (empty) field, same shape as x.
        """
        if mode is None:
            mode = self.DEFAULT_FIELD_MODE

        implicit_field = self._implicit_field_at(x, y, z)

        # Thickness and level at these points: from set_point_function() if one was set,
        # else the stored self.thickness / the level argument if it is a constant.
        # An array known only on the grid (e.g. imported from a file) raises a clear error here.
        thickness = self._value_at("thickness", self.thickness, x, y, z)
        level = self._value_at("level", level, x, y, z)

        # Same formulas as compute_density_field()
        if mode == "band":
            return thickness - np.abs(implicit_field - level)
        if mode == "signed":
            return implicit_field - level
        if mode == "signed_inverse":
            return level - implicit_field

        raise ValueError(f"density_field_at supports 'band', 'signed' and 'signed_inverse'; "
                         f"mode {mode!r} needs the whole grid.")


    # =====================================================================
    # 5c) compute_field (deprecated alias)
    # =====================================================================
    def compute_field(self,
                      mode: Optional[str] = None,
                      level: Union[float, np.ndarray] = 0.0) -> np.ndarray:
        """
        ============================================================================
        5c) COMPUTE_FIELD
        Deprecated alias of compute_density_field(), kept so that existing
        scripts and notebooks keep working. Logs a warning, then calls
        compute_density_field(mode, level) and returns its result.
        Will be removed in the next major version (5.0).
        ============================================================================
        """
        logger.warning("compute_field() is deprecated, use compute_density_field() instead.")
        return self.compute_density_field(mode=mode, level=level)

    # =====================================================================
    # 6) save
    # =====================================================================
    def save(self, outfile: str) -> None:
        """
        ============================================================================
        6) SAVE
        Persists TPMS parameters and the computed field to disk using the
        package I/O helper.
        ============================================================================

        PARAMETERS
        ----------
        outfile : str
            Path to the output .npz file.

        RETURNS
        -------
        None
        """
        if self.density_field is None:
            raise RuntimeError("Field has not been computed yet (call compute_density_field).")

        io_ops.save_gyroid_matrices(
            outfile,
            Xres = self.x,
            Yres = self.y,
            Zres = self.z,
            Xperiod=self.px,
            Yperiod=self.py,
            Zperiod=self.pz,
            thickness=self.thickness,
            gyroid_field=self.density_field,
            phase_mode=getattr(self, "phase_mode", self.PHASE_MODE),
        )

    # =====================================================================
    # 7) load
    # =====================================================================
    @classmethod
    def load(cls, infile: str) -> "TPMSModel":
        """
        ============================================================================
        7) LOAD
        Loads saved matrices and returns an instance of the class this was
        called on (e.g. GyroidModel.load(...) returns a GyroidModel).
        ============================================================================

        PARAMETERS
        ----------
        infile : str
            Path to the input .npz file.

        RETURNS
        -------
        model : TPMSModel
            An instance populated with the saved coordinates, parameters,
            and field. Mesh data (verts/faces) is not stored on disk and is
            reset to None.

        EXAMPLE
        -------
        >>> model = GyroidModel.load("gyroid_data.npz")
        """
        x, y, z, px, py, pz, t, density_field = io_ops.load_gyroid_matrices(infile)
        obj = cls.__new__(cls)
        # fill only what is stored; coordinates are unknown from the saved file
        obj.x = x
        obj.y = y
        obj.z = z
        obj.px, obj.py, obj.pz = px, py, pz
        obj.thickness = t
        obj.density_field = density_field
        obj.implicit_field = None
        obj.point_functions = {}
        obj.verts = None
        obj.faces = None
        # phase mode: files saved before it was stored fall back to the class default
        obj.phase_mode = io_ops.load_phase_mode(infile, default=cls.PHASE_MODE)
        return obj

    # =====================================================================
    # 8) generate_mesh
    # =====================================================================
    def generate_mesh(
        self,
        iso_level: float = 0.0,
        algo_step_size: int = 1,
        pad_width: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        ============================================================================
        8) GENERATE_MESH
        Generates a triangular surface mesh from the scalar field using the
        mesh_tools helper.
        ============================================================================

        PARAMETERS
        ----------
        iso_level : float, optional
            Isosurface level (default = 0.0).
        algo_step_size : int, optional
            Marching cubes step size (default = 3).
        pad_width : int, optional
            Number of voxels to pad on each face of the volume (default = 5).

        RETURNS
        -------
        verts, faces : (np.ndarray, np.ndarray)
            The generated vertices and faces (also stored on self).
        """
        if self.density_field is None:
            logger.error("Field has not been computed yet. Call compute_density_field() before generate_mesh().")
            return None, None

        self.verts, self.faces = mesh_tools.mesh_from_matrix(
            matrix=self.density_field,
            iso_level=iso_level,
            algo_step_size=algo_step_size,
            x=self.x,
            y=self.y,
            z=self.z,
            pad_width=pad_width)

        logger.info(f"Generated mesh with {len(self.faces)} faces")
        return self.verts, self.faces


    # =====================================================================
    # 8b) generate_mesh_adaptive
    # =====================================================================
    def generate_mesh_adaptive(self,
                               number_of_subdivisions: int,
                               mode: Optional[str] = "band",
                               level: float = 0.0,
                               baseplate_thickness: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        ============================================================================
        8b) GENERATE_MESH_ADAPTIVE
        Generates the surface mesh with adaptive_meshing: the field is
        evaluated on a coarse grid, and only the cells near the surface are
        refined, number_of_subdivisions times, before marching cubes.
        The box is the one covered by the model's grid (self.x, self.y, self.z).
        ============================================================================

        PARAMETERS
        ----------
        self : TPMSModel
            The TPMS model instance containing the grid and parameters.
        number_of_subdivisions : int
            Final cell size = coarse cell size / 2**number_of_subdivisions.
        mode : str, optional
            "band", "signed" or "signed_inverse" (see density_field_at).
        level : float, optional
            Reference implicit_field value (default 0.0).
        baseplate_thickness : float, optional
            Thickness of the solid plates at both z ends of the box, same units
            as self.z. 0 = no plates (default). Exact thickness, not rounded to
            whole grid slices like add_baseplates().

        RETURNS
        -------
        verts, faces : (np.ndarray, np.ndarray)
            The generated vertices and faces (also stored on self).
        """
        # The box covered by the model's grid, from its first to its last point along each axis
        origin = np.array([self.x.min(), self.y.min(), self.z.min()])
        box_size = np.array([self.x.max(), self.y.max(), self.z.max()]) - origin

        # ---- 1) create the field function for adaptive_meshing.create_cells() ----
        def field_function(x, y, z):
            # refine_cells works in a box starting at 0: shift to the model's real positions
            values = self.density_field_at(x, y, z, mode, level)
            if baseplate_thickness > 0:
                # plate: positive (solid) closer than baseplate_thickness to the bottom or top of the box
                distance_to_nearest_end = np.minimum(z - origin[2], box_size[2] + origin[2] - z)
                plate = baseplate_thickness - distance_to_nearest_end
                values = np.maximum(values, plate)          # union: solid if lattice OR plate
            return values

        # ---- 2) create the cells and run the adaptive res algorithm ----
        Cells = adaptive_meshing.create_cells(x=self.x,
                                                y=self.y,
                                                z=self.z,
                                                field_function=field_function)
        Cells = adaptive_meshing.refine_cells(cells=Cells, 
                                              number_of_subdivisions=number_of_subdivisions)

        # ---- 3) mesh the resulting adaptive cells ----
        self.verts, self.faces = adaptive_meshing.mesh_cells(cells=Cells)

        logger.info(f"Generated adaptive mesh with {len(self.faces)} faces")
        return self.verts, self.faces
    
    # =====================================================================
    # 9) simplify_mesh
    # =====================================================================
    def simplify_mesh(self, target_faces: float = 10000, mode: str = "pyvista"):
        """
        ============================================================================
        9) SIMPLIFY_MESH
        Simplifies the current mesh with mesh_tools.simplify_mesh, then keeps
        only its largest connected component (mesh_tools.keep_largest_connected_component).
        The result replaces self.verts / self.faces and is also returned.
        ============================================================================

        PARAMETERS
        ----------
        target_faces : float, optional
            If <= 1.0: fraction of faces to keep (e.g. 0.5 keeps 50%).
            If > 1.0: number of faces to keep (default = 10000).
            Removing the smaller connected components afterwards can leave
            fewer faces than this target.
        mode : str, optional
            Simplification backend, passed to mesh_tools.simplify_mesh:
            "pyvista" (default, PyVista decimate_pro),
            "trimesh" (trimesh vertex clustering) or
            "open3d" (Open3D quadric decimation).

        RETURNS
        -------
        verts, faces : (np.ndarray, np.ndarray)
            The simplified vertices and faces (also stored on self).
            None if no mesh has been generated yet (an error is logged,
            nothing is raised).

        RAISES
        ------
        Whatever mesh_tools.simplify_mesh raises (TypeError, ValueError,
        RuntimeError; see there).
        """
        if self.verts is None or self.faces is None:
            logger.error("Mesh has not been generated yet.")
            return

        self.verts, self.faces = mesh_tools.simplify_mesh(self.verts, self.faces, target=target_faces, mode=mode)

        # keep the largest connected component and discard stray pieces
        self.verts, self.faces = mesh_tools.keep_largest_connected_component(self.verts, self.faces)

        logger.info(f"Mesh simplified to {len(self.faces)} faces")
        return self.verts, self.faces

    # =====================================================================
    # 10) export_stl
    # =====================================================================
    def export_stl(self, filepath: str) -> None:
        """
        ============================================================================
        10) EXPORT_STL
        Exports the current mesh as an STL file.
        ============================================================================

        PARAMETERS
        ----------
        filepath : str
            Output path (without extension); ".stl" is appended.

        RETURNS
        -------
        None
        """
        if self.verts is None or self.faces is None:
            logger.error("Mesh has not been generated yet.")
            return

        mesh_tools.export_as_STL(self.verts, self.faces, filepath+'.stl')
        logger.info(f"STL exported to: {filepath}.stl")

    # =====================================================================
    # 11) save_mesh_preview
    # =====================================================================
    def save_mesh_preview(self, html_path: str, show_normal_colorscale: bool = True) -> None:
        """
        ============================================================================
        11) SAVE_MESH_PREVIEW
        Saves an interactive HTML preview of the mesh (via viz helper).
        ============================================================================

        PARAMETERS
        ----------
        html_path : str
            Output HTML file path (without extension).
        show_normal_colorscale : bool, optional
            If True (default), colors faces based on normal vectors.

        RETURNS
        -------
        None
        """
        if self.verts is None or self.faces is None:
            logger.error("Mesh has not been generated yet.")
            return

        viz.save_mesh_as_html(self.faces, self.verts, html_path, show_normal_colorscale=show_normal_colorscale)

    # =====================================================================
    # 12) check_mesh_quality
    # =====================================================================
    def check_mesh_quality(self) -> bool:
        """
        ============================================================================
        12) CHECK_MESH_QUALITY
        Checks mesh validity and returns a boolean indicating if the mesh is
        valid.
        ============================================================================

        PARAMETERS
        ----------
        None

        RETURNS
        -------
        is_valid : bool
            True if the mesh is watertight, winding-consistent, and not
            self-intersecting.
        """
        if self.verts is None or self.faces is None:
            raise RuntimeError("Mesh has not been generated yet.")

        info = mesh_tools.check_mesh_validity(self.verts, self.faces)
        if info["watertight"] and info["winding_consistent"] and not info["self_intersecting"]:
            validty = True
        else:
            validty = False
        return validty

    # =====================================================================
    # 13) keep_largest_connected_component
    # =====================================================================
    def keep_largest_connected_component(self):
        """
        ============================================================================
        13) KEEP_LARGEST_CONNECTED_COMPONENT
        Convenience wrapper to the mesh_tools function.
        ============================================================================

        PARAMETERS
        ----------
        None

        RETURNS
        -------
        None
        """
        self.verts, self.faces = mesh_tools.keep_largest_connected_component(self.verts, self.faces)

    # =====================================================================
    # 14) add_baseplates
    # =====================================================================
    def add_baseplates(
            self,
            thickness: float = 5.0,
        ) -> None:
        """
        ============================================================================
        14) ADD_BASEPLATES
        Adds solid baseplates on the two ends of the z-axis with given physical
        thickness (same units as self.z). The method preserves the 3D shape of
        self.density_field and sets voxels inside the baseplate regions to 1.
        ============================================================================

        PARAMETERS
        ----------
        thickness : float, optional
            Baseplate thickness in the same units as self.z (default = 5.0).

        RETURNS
        -------
        None
        """
        if self.density_field is None:
            raise RuntimeError("Field not computed: call compute_density_field() before add_baseplates().")
        if self.z is None:
            raise RuntimeError("Grid coordinates missing: self.z is required to compute baseplate thickness in z.")

        # extract 1D z-coordinate along the third axis (assumes indexing 'ij' meshgrid)
        z_line = np.asarray(self.z[0, 0, :])
        if z_line.ndim != 1:
            raise RuntimeError("Unexpected z-grid shape; expected 1D slice along z axis at [0,0,:].")

        # count how many z-slices lie below the requested thickness
        n = np.abs(self.z[0,0,1] - self.z[0,0,0])  # distance of one slice
        N = int(thickness/n)                       # number of slices to fill

        # clamp to valid range
        nz = self.density_field.shape[2]
        if N <= 0:
            logger.info("Requested baseplate thickness is zero or smaller than grid spacing; no baseplates added.")
            return
        if N >= nz:
            logger.warning("Requested baseplate thickness >= entire z-size; filling whole volume.")
            N = nz

        # set the bottom and top n slices to solid (use in-place assignment to preserve dtype/shape)
        self.density_field[:, :, 0:N] = 1
        self.density_field[:, :, -N:] = 1

        logger.info(f"Added baseplates of thickness {thickness} units ({N} z-slices).")

    # =====================================================================
    # 15) fix_mesh
    # =====================================================================
    def fix_mesh(self):
        """
        ============================================================================
        15) FIX_MESH
        Convenience wrapper to the mesh_tools fix_mesh function.
        ============================================================================

        PARAMETERS
        ----------
        None

        RETURNS
        -------
        None
        """
        if self.verts is None or self.faces is None:
            raise RuntimeError("Mesh has not been generated yet.")

        self.verts, self.faces = mesh_tools.fix_mesh(self.verts, self.faces)

    # =====================================================================
    # 16) smooth_mesh
    # =====================================================================
    def smooth_mesh(self, 
                    smoothing_factor: float = 0.5, 
                    manual: bool = False,
                    manual_iterations: int = 10,
                    max_iterations: int = 100):
        """
        ============================================================================
        16) SMOOTH_MESH
        Smooths the current mesh in place with Taubin smoothing. By default
        it calls mesh_tools.auto_smooth_mesh, which smooths in batches and
        stops once the mesh roughness stops improving. With manual=True it
        calls mesh_tools.smooth_mesh with a fixed number of iterations.
        ============================================================================

        PARAMETERS
        ----------
        smoothing_factor : float, optional
            Smoothing strength s, between 0 and 1 (default = 0.5): the
            fraction of the highest-frequency noise removed per iteration.
            Passed to mesh_tools.smooth_mesh / auto_smooth_mesh; see
            mesh_tools.smooth_mesh for how lambda and mu are computed from it.
        manual : bool, optional
            If False (default), use auto_smooth_mesh (automatic stopping).
            If True, run exactly manual_iterations iterations with smooth_mesh.
        manual_iterations : int, optional
            Number of Taubin iterations when manual=True (default = 10).
            Ignored otherwise.
        max_iterations : int, optional
            Upper limit on the total iterations when manual=False
            (default = 100). Ignored otherwise.

        RETURNS
        -------
        None
            self.verts and self.faces are replaced by the smoothed mesh.

        """
        if self.verts is None or self.faces is None:
            raise RuntimeError("Mesh has not been generated yet.")

        #self.verts, self.faces = mesh_tools.smooth_mesh(self.verts, self.faces, smoothing_factor=smoothing_factor)
        if manual:
            self.verts, self.faces = mesh_tools.smooth_mesh(verts = self.verts, 
                                                            faces = self.faces, 
                                                            smoothing_factor = smoothing_factor, 
                                                            iterations = manual_iterations)
        else:
            self.verts, self.faces = mesh_tools.auto_smooth_mesh(verts = self.verts, 
                                                                faces = self.faces,
                                                                smoothing_factor = smoothing_factor,
                                                                max_iterations = max_iterations)

# =====================================================================
# 17) create_a_tpms
# =====================================================================
def create_a_tpms(model_cls,
                  x: np.ndarray,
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
                  field_mode: Optional[str] = None):
    """
    ============================================================================
    17) CREATE_A_TPMS
    Generic convenience pipeline shared by every TPMS type: build the model,
    compute the field, generate/simplify the mesh, and save results. Each
    TPMS submodule (tpms_gyroid.py, tpms_schwartzp.py, ...) exposes a thin,
    identically-named wrapper (e.g. `create_a_gyroid`) around this function
    so existing call sites don't need to know about model_cls.
    ============================================================================

    PARAMETERS
    ----------
    model_cls : type
        A TPMSModel subclass to instantiate (e.g. GyroidModel, SchwartzPModel).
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
        Field computation mode passed to compute_density_field(). Defaults to the
        model class's own DEFAULT_FIELD_MODE when not given.

    RETURNS
    -------
    success : bool
        True if a valid mesh was generated and exported, False otherwise.
    """
    model_dist = model_cls(x, y, z, px, py, pz, t)
    model_dist.compute_density_field(mode=field_mode)
    if baseplate_thickness > 0.0:
        model_dist.add_baseplates(thickness=baseplate_thickness)
    #model_dist.save(save_path + ".npz")

    #generate mesh
    model_dist.generate_mesh(algo_step_size=step_size)
    model_dist.smooth_mesh(smoothing_factor= 0.9)

    model_dist.simplify_mesh(target_faces = simplification_factor, mode="trimesh")
    model_dist.smooth_mesh(smoothing_factor= 0.6)
    model_dist.fix_mesh()
    is_valid = model_dist.check_mesh_quality()
    #save preview and stl
    model_dist.save_mesh_preview(save_path)
    if not is_valid:
        logger.warning("Generated mesh is not valid. Will ignore this one.")
        return False  # Signal failure to caller
    model_dist.export_stl(save_path)
    return True  # Signal success to caller
