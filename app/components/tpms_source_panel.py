# triply: design, meshing, simulation and CT analysis of TPMS structures
# Copyright (C) 2026, Empa, Laboratory for High Performance Ceramics (201), Corentin Foucher
# SPDX-License-Identifier: MIT


from typing import Callable, Optional, Tuple, Union

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from triply.mesh_tools import _taubin_coefficients_from_strength
from triply.TPMS_classes.tpms_custom import CustomTPMSModel
from app.components.equation_input import evaluate_custom_inputs, EquationError, make_field_function
from app.components.file_picker import browse_file
from app.components.import_TPMS_files import import_matrix_from_file
from app.components.equation_input import render_equation_input

# ---- Field modes (label -> TPMSModel.compute_density_field(mode=...) argument) ----
FIELD_MODES = {
    "Distance": "distance",
    "Signed": "signed",
    "Signed (inverted)": "signed_inverse",
    "Band": "band",
}

FIELD_HELPS = {
    "Distance": "The density field is computed as the distance (defined by the thickness) to an iso-surface (defined by the threshold).",
    "Signed": "The density field is computed by implicit_field > threshold.",
    "Signed (inverted)": "The density field is computed by implicit_field < threshold.",
    "Band": (
        "Sheet around the iso-surface implicit_field = threshold. Density field is camputed as "
        "density_field = thickness - |implicit_field - threshold|, "
        "Thickness is in implicit-field units, not physical units."
        "Faster than Distance, but only an approximation of a constant-thickness wall."
    ),
}

# Reverse of FIELD_MODES ("distance" -> "Distance"), for turning the internal
# mode string back into its display label - e.g. for the "ignored in mode X"
# caption in render_thickness(), which only receives field_mode.
FIELD_MODE_LABELS = {v: k for k, v in FIELD_MODES.items()}

# SKELETAL_MODES: threshold defines the solid region directly, no thickness used
# SHEET_MODES: threshold locates a surface that's then thickened
# Also imported by app/pages/1_Generate_TPMS.py for its generate-dispatch branching.
SKELETAL_MODES = ("signed", "signed_inverse")
SHEET_MODES = ("band", "distance")


"""
#=====================================================================================================================
0 - (reserved)
1 - _adapt_resolution
1b - _geometry_to_signed_field
2 - render_field_mode
3 - load_STL
4 - render_threshold
5 - render_thickness
6a - find_unsupported_adaptive_inputs
6 - generate_ui_tpms
7 - pad_to_square
8 - render_period_input
9 - make_grid
10 - conformal_coords   (helpers _arc_scale, documentation_cyl_and_sphere_systems)
11 - _compute_kept_fraction
12 - _build_smoothing_figure
13 - render_smoothing_preview
#=====================================================================================================================
"""


# =====================================================================
# 1) _adapt_resolution
# =====================================================================
def _adapt_resolution(field:np.ndarray, params) -> np.ndarray:
    """
    ============================================================================
    1) _ADAPT_RESOLUTION
    Resamples an imported field/geometry array to match the requested grid
    resolution, warning the user in the UI that this happened.
    ============================================================================

    PARAMETERS
    ----------
    field : np.ndarray
        Imported voxel array whose shape doesn't match params.resolution.
    params : TPMSParams
        Generation settings bundle; params.resolution gives the target size
        along each axis.

    RETURNS
    -------
    field : np.ndarray
        The array resampled to (params.resolution,) * 3.
    """
    st.warning(f"Imported field shape {field.shape} does not match the expected resolution ({params.resolution}, {params.resolution}, {params.resolution}). Field will be resampled to the requested resolution.")
    from triply import voxel_tools
    field = voxel_tools.interpolate_voxel_grid(field, params.resolution, params.resolution, params.resolution)
    return field


# =====================================================================
# 1b) _geometry_to_signed_field
# =====================================================================
def _geometry_to_signed_field(geometry: np.ndarray, params) -> np.ndarray:
    """
    ============================================================================
    1b) _GEOMETRY_TO_SIGNED_FIELD
    Turns a binary geometry mask into a smooth signed field on the TPMS grid:
    > 0 inside, < 0 outside, 0 on the geometry surface (sub-voxel accurate).
    ============================================================================

    PARAMETERS
    ----------
    geometry : np.ndarray
        Binary voxel array (solid where > 0.5), any shape.
    params : TPMSParams
        Generation settings bundle; params.resolution gives the target size
        along each axis.

    RETURNS
    -------
    signed_field : np.ndarray
        Array of shape (params.resolution,) * 3, values in [-1, 1].

    NOTES
    -----
    The mask is blurred (sigma = 1 target voxel) before resampling, so the
    0.5 level follows the real surface instead of the voxel staircase.
    Features thinner than ~2 voxels are smoothed away.
    """
    import scipy.ndimage
    mask = (geometry > 0.5).astype(float)
    # one target voxel, expressed in source voxels (at least 1 source voxel)
    sigma = [max(1.0, source_size / params.resolution) for source_size in mask.shape]
    smoothed = scipy.ndimage.gaussian_filter(mask, sigma=sigma, mode="nearest")
    if smoothed.shape != (params.resolution, params.resolution, params.resolution):
        smoothed = _adapt_resolution(smoothed, params)
    return 2.0 * (smoothed - 0.5)


# =====================================================================
# 2) render_field_mode
# =====================================================================
def render_field_mode() -> str:
    """
    ============================================================================
    2) RENDER_FIELD_MODE
    Draws the "Field mode" selectbox and returns the selected mode.
    ============================================================================

    PARAMETERS
    ----------
    None

    RETURNS
    -------
    field_mode : str
        One of "distance", "signed", "signed_inverse", "band".
    """
    mode_label = st.selectbox(
        "Field Calculation Mode", list(FIELD_MODES.keys()), index=0,
        key="tpms_field_mode",
        help=FIELD_HELPS[st.session_state.get("tpms_field_mode", "Distance")],
    )
    return FIELD_MODES[mode_label]

# =====================================================================
# 3) load_STL
# =====================================================================
@st.cache_data(show_spinner="load STL...", max_entries=4)
def load_STL(stl_path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    ============================================================================
    3) LOAD_STL
    Loads an STL file and returns its vertices and faces as numpy arrays.
    ============================================================================

    PARAMETERS
    ----------
    stl_path : str
        Path to the STL file.

    RETURNS
    -------
    verts : np.ndarray
        Array of shape (N, 3) containing the vertex coordinates.
    faces : np.ndarray
        Array of shape (M, 3) containing the indices of the vertices that
        form each triangular face.
    """
    from stl import mesh


    
    # Load the STL file
    your_mesh = mesh.Mesh.from_file(stl_path)

    # each triangle's 3 corners, stacked: (3 * number_of_triangles, 3)
    triangle_corners = your_mesh.vectors.reshape(-1, 3)
    # merge identical corners: verts = distinct points,
    # corner_to_vertex[n] = which distinct point corner n is
    verts, corner_to_vertex = np.unique(triangle_corners, axis=0, return_inverse=True)
    # group the corner indices back into triangles (reshape also guards
    # against NumPy versions that return the inverse as (N, 1))
    faces = corner_to_vertex.reshape(-1, 3)

    # Get the vertices and faces
    #verts = your_mesh.vectors.reshape(-1, 3)
    #faces = np.arange(len(verts)).reshape(-1, 3)

    return verts, faces

# =====================================================================
# 4) render_threshold
# =====================================================================
def render_threshold(field_mode: str, params) -> Tuple[Union[float, np.ndarray], Optional[Callable]]:
    """
    ============================================================================
    4) RENDER_THRESHOLD
    Draws the threshold/level widget appropriate for field_mode and returns
    its value.
    ============================================================================

    PARAMETERS
    ----------
    field_mode : str
        The value returned by render_field_mode(). Depending on the mode,
        the threshold widget is either a number_input or not drawn at all
        (band mode ignores threshold entirely).

    RETURNS
    -------
    threshold : float or np.ndarray
        The level/threshold value (constant), or its values on the grid
        (custom equation or imported file).
    threshold_function : callable or None
        "Custom equation" only: the same equation as a function of ANY points,
        threshold_function(x, y, z), so adaptive meshing can evaluate it between
        grid points. None for "Constant" and "Import from file".
    """
    threshold_field_source = st.segmented_control( "Threshold", ["Constant", "Custom equation", "Import from file"], default="Constant", key="tpms_threshold_source",)
    if threshold_field_source == "Constant":
        value = st.number_input(
            "Field threshold",
            value=0.0, key="tpms_threshold", label_visibility="collapsed")
        return value, None
    elif threshold_field_source == "Custom equation":
        custom_threshold_equation = render_equation_input(label="Custom threshold", 
                                                        default_equation = "0.3 + 0.8 * x / max(abs(x))", 
                                                        key_prefix="tpms_threshold_eq",
                                                        size_x=params.size_x,
                                                        size_y=params.size_y,
                                                        size_z=params.size_z,
                                                        origin_x=params.origin_x, origin_y=params.origin_y, origin_z=params.origin_z)
        if custom_threshold_equation is None:
            st.error("Please enter a valid custom threshold equation.")
            return np.full_like(params.u, 0.0), None
        else:
            custom_threshold = evaluate_custom_inputs(custom_threshold_equation, params.u, params.v, params.w)
            # the same equation as a function of ANY points (needed by adaptive meshing)
            custom_threshold_function = make_field_function(
                custom_threshold_equation, params.u, params.v, params.w
            )
            return np.array(custom_threshold), custom_threshold_function
    elif threshold_field_source == "Import from file":
        browse_file(
                key="tpms_threshold_matrix_path",
                title=f"Select a threshold matrix file",
                filetypes=[("Numpy files", "*.npy"), ("All files", "*.*")],
            )
        # import the matrix from file
        threshold_matrix = import_matrix_from_file(
            file_path=st.session_state["tpms_threshold_matrix_path"])
        if threshold_matrix is not None:
            if threshold_matrix.shape != (params.resolution,) * 3:
                    threshold_matrix = _adapt_resolution(threshold_matrix, params)
            return threshold_matrix, None

    return 0.0, None
            

# =====================================================================
# 5) render_thickness
# =====================================================================
def render_thickness(
    field_mode: str,
    params,
) -> Tuple[Union[float, np.ndarray], Optional[Callable]]:
    """
    ============================================================================
    5) RENDER_THICKNESS
    Draws the "Thickness" widget,
    when the caller already has its own thickness source - shows a caption
    instead.
    ============================================================================

    PARAMETERS
    ----------
    field_mode : str
        The value returned by render_field_mode().

    RETURNS
    -------
    thickness : float or np.ndarray
        The thickness (constant), or its values on the grid (custom equation
        or imported file).
    thickness_function : callable or None
        "Custom equation" only: the same equation as a function of ANY points,
        thickness_function(x, y, z), so adaptive meshing can evaluate it between
        grid points. None for "Constant" and "Import from file".
    """

    if field_mode not in SHEET_MODES:
        mode_label = FIELD_MODE_LABELS.get(field_mode, field_mode)
        st.caption(
            f"Note: thichkness is not used in {mode_label}' mode."
        )
        return 0.0, None  # thickness is ignored in skeletal modes

    if field_mode in SHEET_MODES:
        #thickness_field_source = st.radio("Field Thickness", ["Constant", "Custom equation", "Import from file"], horizontal=True, key="thickness_field_source")
        thickness_field_source = st.segmented_control( "Thickness", ["Constant", "Custom equation", "Import from file"], default="Constant", key="tpms_thickness_source",)
        if thickness_field_source == "Constant":
            return st.number_input("Thickness", value=0.6, min_value=0.05, key="tpms_thickness", label_visibility="collapsed"), None
        elif thickness_field_source == "Custom equation":
            custom_thickness_equation = render_equation_input(label="Custom thickness equation", 
                                                              default_equation = "0.3 + 0.8 * x / max(abs(x))", 
                                                              key_prefix="tpms_thickness_eq",
                                                              size_x=params.size_x, size_y=params.size_y, size_z=params.size_z,
                                                              origin_x=params.origin_x, origin_y=params.origin_y, origin_z=params.origin_z)
            if custom_thickness_equation is None:
                st.error("Please enter a valid custom thickness equation.")
                return 1.0, None
            else:
                custom_thickness = evaluate_custom_inputs(custom_thickness_equation, params.u, params.v, params.w)
                # the same equation as a function of ANY points (needed by adaptive meshing)
                custom_thickness_function = make_field_function(
                    custom_thickness_equation, params.u, params.v, params.w
                )
                return custom_thickness, custom_thickness_function
        elif thickness_field_source == "Import from file":
            browse_file(
                    key="tpms_thickness_matrix_path",
                    title=f"Select a thickness matrix file",
                    filetypes=[("Numpy files", "*.npy"), ("All files", "*.*")],
                )
            # import the matrix from file
            thickness_matrix = import_matrix_from_file(
                file_path=st.session_state["tpms_thickness_matrix_path"])
            if thickness_matrix is not None:
                if thickness_matrix.shape != (params.resolution,) * 3:
                        thickness_matrix = _adapt_resolution(thickness_matrix, params)
                return thickness_matrix, None
    return 0.0, None


# =====================================================================
# 6a) find_unsupported_adaptive_inputs
# =====================================================================
def find_unsupported_adaptive_inputs(params) -> list:
    """
    ============================================================================
    6a) FIND_UNSUPPORTED_ADAPTIVE_INPUTS
    Lists the current inputs that adaptive resolution cannot use. Adaptive
    meshing evaluates the field at ANY point (the corners of the refined
    cells), so every input must be a constant or a function of position:
    anything known only on the grid (an array) cannot be used.
    ============================================================================

    PARAMETERS
    ----------
    params : TPMSParams
        The generation settings bundle from 1_Generate_TPMS.py.

    RETURNS
    -------
    reasons : list of str
        One sentence per unsupported input. Empty list: adaptive resolution
        can run with these inputs.
    """
    reasons = []

    # "distance" needs a distance transform over the whole grid
    if params.field_mode == "distance":
        reasons.append("The Distance field mode needs the whole grid: choose Band, Signed or Signed (inverted).")

    # in Cylindrical / Spherical mode the field is computed in (u, v, w) on the grid, then kept only as an array
    if params.grid_mode != "Cartesian":
        reasons.append(f"The {params.grid_mode} grid mode is only available with the regular grid: choose Cartesian.")

    # an imported implicit field exists only on the grid
    if params.implicit_field_source == "Import from file":
        reasons.append("An implicit field imported from a file is only known on the grid: "
                       "use a Built-in type or a Custom equation.")

    # periods: a constant, or a Custom equation (kept as a function) are fine; an imported matrix is not
    if params.implicit_field_source == "Built-in type":
        for axis, period, period_function in (("X", params.px, params.px_function),
                                              ("Y", params.py, params.py_function),
                                              ("Z", params.pz, params.pz_function)):
            if np.ndim(period) != 0 and period_function is None:
                name = "Phase" if params.phase_mode == "direct" else "Period"
                reasons.append(f"{name} {axis} imported from a file is only known on the grid: use Custom.")

    # threshold and thickness: a constant, or a Custom equation (kept as a function) are fine; an imported matrix is not
    if np.ndim(params.threshold) != 0 and params.threshold_function is None:
        reasons.append("A threshold imported from a file is only known on the grid: use Constant or Custom equation.")
    if np.ndim(params.thickness) != 0 and params.thickness_function is None:
        reasons.append("A thickness imported from a file is only known on the grid: use Constant or Custom equation.")

    # the geometry combination edits the density field on the grid, which adaptive meshing never reads
    if params.geometry is not None:
        reasons.append("Combining with an existing geometry works on the grid only: untick it.")

    return reasons


# =====================================================================
# 6) generate_ui_tpms
# =====================================================================
def generate_ui_tpms(
    params,
    BUILTIN_TYPES: dict,
) -> None:
    """
    ============================================================================
    6) GENERATE_UI_TPMS
    Builds the TPMS model for the current gui inputs,
    computes its density field and mesh, and stores the result in
    st.session_state["current_model"]
    ============================================================================

    PARAMETERS
    ----------
    params : TPMSParams
        The generation settings bundle from 1_Generate_TPMS.py (grid size,
        resolution, field mode, threshold, baseplate thickness, mesh
        simplification/smoothing options). For "Built-in type", also
        supplies params.thickness.
    BUILTIN_TYPES : dict
        Maps a built-in type label (e.g. "Gyroid") to its TPMSModel
        subclass. Only used when source == "Built-in type".

    RETURNS
    -------
    None

    RAISES
    ------
    ValueError
        If params.field_mode is not one of the known SKELETAL_MODES/
        SHEET_MODES values.

    NOTES
    -----
    - EquationError raised by evaluate_custom_inputs() is caught internally
      and shown as a Streamlit error message rather than propagating.
    - With adaptive resolution on, inputs it cannot use (see
      find_unsupported_adaptive_inputs) stop the run before any computation,
      with an error message listing them.
    """
    #x, y, z = params.x, params.y, params.z   # physical Cartesian grid, used for meshing
    # coordinates the equation is evaluated in (= x, y, z in Cartesian mode)
    #grid_mode = params.grid_mode or "Cartesian"
    #periods = (params.px, params.py, params.pz) if params.implicit_field_source == "Built-in type" else (None, None, None)
    # u, v, w are the coordinates in which the TPMS equation is evaluated, they 
    # are different from x,y,z in the case where we use cylindrical or spherical coordinate sytem.
    #params.u, params.v, params.w = conformal_coords(x, y, z, grid_mode, periods)

    # ----- gate: stop before any computation if adaptive resolution cannot use these inputs ------
    if params.adaptive_resolution:
        reasons = find_unsupported_adaptive_inputs(params)
        if reasons:
            st.error("Adaptive resolution cannot run with these inputs:\n"
                     + "\n".join(f"- {reason}" for reason in reasons)
                     + "\n\nChange them, or turn Adaptive resolution off.")
            return

    try:
        with st.spinner("Computing field and generating mesh..."):
            # ----- Built-in type ------
            if params.implicit_field_source == "Built-in type":
                if params.grid_mode == "Cartesian":
                    model = BUILTIN_TYPES[params.type_name](params.x, params.y, params.z, params.px, params.py, params.pz, params.thickness)
                    # "classical"/"improved": px/py/pz are periods; "direct": they are phase fields (in cycles)
                    model.set_phase_mode(params.phase_mode)
                    # custom periods: keep their functions, so the model can evaluate them at any point (adaptive meshing)
                    for name, period_function in (("px", params.px_function), ("py", params.py_function), ("pz", params.pz_function)):
                        if period_function is not None:
                            model.set_point_function(name, period_function)
                else:
                    # evaluate the TPMS equation in (u, v, w), then hand the field to a
                    # model living on the Cartesian grid (meshing needs a regular box)
                    curved = BUILTIN_TYPES[params.type_name](params.u, params.v, params.w, params.px, params.py, params.pz, params.thickness)
                    model = CustomTPMSModel(params.x, params.y, params.z, params.thickness, field=curved._implicit_field())

            # ----- Custom equation ------
            elif params.implicit_field_source == "Custom equation":
                params.field = evaluate_custom_inputs(params.custom_equation, params.u, params.v, params.w)
                # same equation, at any points (used by adaptive meshing)
                custom_field_function = make_field_function(params.custom_equation, params.u, params.v, params.w)
                model = CustomTPMSModel(params.x, params.y, params.z, params.thickness,
                                        field=params.field, field_function=custom_field_function)

            # ----- Import from file ------
            elif params.implicit_field_source == "Import from file":
                model = CustomTPMSModel(params.x, params.y, params.z, params.thickness, field=params.field)

            # ----- custom threshold / thickness: keep their functions, so the model can evaluate them at any point (adaptive meshing) ------
            # Cartesian only: the functions take (u, v, w), which equal (x, y, z) only on the Cartesian grid.
            # In Cylindrical / Spherical mode the model keeps the arrays computed in (u, v, w).
            if params.grid_mode == "Cartesian":
                for name, point_function in (("level", params.threshold_function), ("thickness", params.thickness_function)):
                    if point_function is not None:
                        model.set_point_function(name, point_function)

            # ---- compute density_field ------
            if params.field_mode in SKELETAL_MODES:   # "signed", "signed_inverse"
                model.compute_density_field(mode=params.field_mode, level=params.threshold)
            elif params.field_mode in SHEET_MODES:   # "band", "distance"
                model.compute_density_field(mode=params.field_mode, level=params.threshold)
            else:
                raise ValueError(f"Unknown field mode: {params.field_mode}")

            # ----- add baseplates ------
            if params.baseplate_thickness > 0:
                model.add_baseplates(thickness=params.baseplate_thickness)

            # ----- combine with imported geometry ------
            if params.geometry is not None:
                # smooth signed field (> 0 inside the geometry), combined with min / max (CSG on implicit fields)
                geometry_field = _geometry_to_signed_field(params.geometry, params)
                if params.combination_type == "Union":
                    model.density_field = np.maximum(model.density_field, geometry_field)
                elif params.combination_type == "Intersection":
                    model.density_field = np.minimum(model.density_field, geometry_field)
                elif params.combination_type == "Substraction":
                    model.density_field = np.minimum(model.density_field, -geometry_field)
                else:
                    st.error(f"Unknown combination type: {params.combination_type}")

            # ----- generate mesh ------
            st.session_state["current_field_range"] = (float(model.implicit_field.min()), float(model.implicit_field.max()))
            # adaptive resolution meshing
            if params.adaptive_resolution:
                model.generate_mesh_adaptive(
                    number_of_subdivisions=params.number_of_subdivisions,
                    mode=params.field_mode, level=params.threshold,
                    baseplate_thickness=params.baseplate_thickness)
            else:
                model.generate_mesh(iso_level=0)
            # smoothing
            if params.auto_smooth:
                model.smooth_mesh(smoothing_factor=params.smoothing_factor)
            else:
                model.smooth_mesh(smoothing_factor=params.smoothing_factor, manual=True, manual_iterations=params.number_of_smoothing_passes)
            # simplification
            target_faces = params.max_faces_count if params.max_faces else params.simplification_factor
            if params.max_faces or params.simplification_factor != 1.0:
                model.simplify_mesh(target_faces=target_faces)
            model.fix_mesh()
            is_valid = model.check_mesh_quality()

        st.session_state["current_model"] = model

        if not is_valid:
            st.warning(
                "Generated mesh failed validity checks (not watertight / "
                "self-intersecting). Try a coarser grid, a different "
                "thickness, or a different field mode."
            )
        else:
            st.success(f"Mesh generated: {len(model.faces)} faces.")
    except EquationError as e:
        st.error(f"Equation error: {e}")



# =====================================================================
# 7) pad_to_square
# =====================================================================

def pad_to_square(matrix, pad_value=0):
    """
    ============================================================================
    7) PAD_TO_SQUARE
    Pads a matrix with a constant value so every axis matches the largest
    axis, making the array square along each dimension.
    ============================================================================

    PARAMETERS
    ----------
    matrix : np.ndarray
        The array to pad.
    pad_value : scalar, optional
        The constant fill value used for padding (default = 0).

    RETURNS
    -------
    padded : np.ndarray
        The padded array, with each dimension equal to max(matrix.shape).
    """
    target = max(matrix.shape)
    pad_width = [(0, target - dim) for dim in matrix.shape]
    return np.pad(matrix, pad_width=pad_width, mode="constant", constant_values=pad_value)


# =====================================================================
# 8) render_period_input
# =====================================================================
def render_period_input(
    axis: str,
    params,
    default: float = 5.0,
    disable_complex_options: bool = False,
) -> Tuple[Optional[Union[float, np.ndarray]], Optional[Callable]]:
    """
    ============================================================================
    8) RENDER_PERIOD_INPUT
    Draws the "Period <axis>" input for one grid axis: a segmented control
    to choose between a constant value and an imported per-voxel period
    field, plus the widget for whichever source is selected. Replaces three
    near-identical copies of this logic (one per axis) that used to live
    inline in 1_Generate_TPMS.py.
    In "direct" phase mode (params.phase_mode), the input is a phase field
    in cycles ("Phase <axis>") instead of a period: Constant is not offered
    (a constant phase is not a TPMS), and its widgets use their own keys
    (tpms_phase_{x}_...) so switching modes keeps both sets of inputs.
    ============================================================================

    PARAMETERS
    ----------
    axis : str
        Axis label, e.g. "X", "Y", "Z" - used in widget labels/keys and
        error messages.
    params : TPMSParams
        Generation settings bundle; params.resolution gives the target grid
        size, used to validate/resample an imported period field;
        params.phase_mode ("classical" / "direct") chooses period or phase.
    default : float, optional
        Default value for the "Constant" number_input (default 5.0).
    disable_complex_options : bool, optional
        Only offer "Constant" (classical mode only).

    RETURNS
    -------
    period : float, np.ndarray, or None
        The period (classical) or phase (direct) on the grid.
    period_function : callable or None
        For the "Custom" source only: the same equation as a function of ANY
        points, period_function(x, y, z), given to the model with
        set_point_function() so that adaptive meshing can evaluate it.
        None for the other sources.
    """
    direct = params.phase_mode == "direct"
    a = axis.lower()
    name = "Phase" if direct else "Period"          # shown in labels and messages
    key_root = f"tpms_phase_{a}" if direct else f"tpms_period_{a}"

    # ------ select source: constant vs custom vs imported matrix -----
    if direct:
        options, default_source = ["Custom", "Import"], "Custom"
    elif not disable_complex_options:
        options, default_source = ["Constant", "Custom", "Import"], "Constant"
    else:
        options, default_source = ["Constant"], "Constant"
    source = st.segmented_control(
        f"{name} {axis}", options,
        default=default_source,
        key=f"{key_root}_source",
        help=("Phase field in cycles: the equation uses sin(2\u03c0\u00b7phase). "
              f"'{a} / 5.0' gives the same result as a constant period of 5.") if direct else None,
    )
    # ------ if source == constant ------
    if source == "Constant":
        return st.number_input(
            f"Period {axis}", value=default, min_value=0.01,
            key=f"tpms_p{a}",label_visibility="collapsed",
        ), None

    # ------ if source == custom ------
    if source == "Custom":
        custom_period_equation = render_equation_input(
            label=f"Custom {name} {axis} equation",
            default_equation=(f"{a} / 5.0" if direct
                              else f"2.0 + 4.0 * {a} / max(abs({a}))"),
            key_prefix=f"{key_root}_eq",
            size_x=params.size_x, size_y=params.size_y, size_z=params.size_z,
            origin_x=params.origin_x, origin_y=params.origin_y, origin_z=params.origin_z
        )
        if custom_period_equation is None:
            st.error(f"Please enter a valid custom {name} {axis} equation.")
            return (None if direct else 5.0), None
        else:
            custom_period = evaluate_custom_inputs(
                custom_period_equation, params.u, params.v, params.w
            )
            # the same equation as a function of ANY points (needed by adaptive meshing)
            custom_period_function = make_field_function(
                custom_period_equation, params.u, params.v, params.w
            )
            custom_period = np.array(custom_period)
            if direct and custom_period.shape != params.x.shape:
                # e.g. a constant equation: a phase must vary in space
                custom_period = np.broadcast_to(custom_period, params.x.shape).copy()
            return custom_period, custom_period_function

    # ------ if source == import ------
    # Render the "Browse..." button and 
    browse_file(
        key=f"{key_root}_matrix_path",
        title=f"Select a {axis.upper()}-{name.lower()} matrix file",
        filetypes=[("Numpy files", "*.npy"), ("All files", "*.*")],
        small_ui=True,
    )
    # import the matrix from file
    period_matrix = import_matrix_from_file(
        file_path=st.session_state[f"{key_root}_matrix_path"]
    )
    # validate the imported matrix
    if period_matrix is None:
        st.error(f"Please select a valid {axis.upper()}-{name.lower()} matrix file.")
        return None, None  # import failed / no file picked yet - already reported
    elif period_matrix.ndim != 3:
        st.error(f"Please select a valid 3D array for {name} {axis}.")
        return None, None
    elif period_matrix.shape != (params.resolution,) * 3:
        period_matrix = _adapt_resolution(period_matrix, params)
    return period_matrix, None

# =====================================================================
# 9) make_grid
# =====================================================================
@st.cache_resource(max_entries=4, show_spinner=False)
def make_grid(size_x: float, size_y: float, size_z: float,
              resolution: int,
              origin_x: float = 0.0, origin_y: float = 0.0, origin_z: float = 0.0,
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ============================================================================
    9) MAKE_GRID
    Builds the (cached, read-only) physical voxel grid: a regular Cartesian
    box [origin, origin + size] sampled with `resolution` points per axis.
    ============================================================================

    PARAMETERS
    ----------
    size_x, size_y, size_z : float
        Box edge lengths.
    resolution : int
        Number of samples per axis.
    origin_x, origin_y, origin_z : float, optional
        Position of the box corner with the smallest coordinates (default 0).

    RETURNS
    -------
    X, Y, Z : np.ndarray
        (res, res, res) coordinate arrays.

    NOTES
    -----
    - This grid is ALWAYS Cartesian, whatever the grid mode: marching cubes,
      the distance transform, the baseplates and the slice viewer all need a
      regular, axis-aligned voxel box. The cylindrical / spherical modes only
      change the coordinates the TPMS equation is evaluated in, see
      conformal_coords().
    """
    X, Y, Z = np.meshgrid(
        np.linspace(origin_x, origin_x + size_x, resolution),
        np.linspace(origin_y, origin_y + size_y, resolution),
        np.linspace(origin_z, origin_z + size_z, resolution),
        indexing="ij",
    )
    for a in (X, Y, Z):
        a.setflags(write=False)
    return X, Y, Z


# =====================================================================
# 10) conformal_coords
# =====================================================================
def _arc_scale(r_ref: float, period) -> float:
    """
    ============================================================================
    _ARC_SCALE
    Length L such that the arc coordinate L*angle wraps an INTEGER number N
    of periods around a full turn (angle 0 -> 2 pi), so there is no seam:
        N = max(1, round(2 pi r_ref / p)),   L = N p / (2 pi).
    At radius r_ref the cells are then ~p long along the circle. With no
    period (custom equation), L = r_ref, i.e. the plain arc length at r_ref.
    A per-voxel period array is replaced by its mean for this choice only.
    ============================================================================

    PARAMETERS
    ----------
    r_ref : float
        Reference radius.
    period : float, ndarray or None
        Period p along the arc (an array is replaced by its mean); None for a
        custom equation.

    RETURNS
    -------
    L : float
        N p / (2 pi), or r_ref if period is None.
    """
    if period is None:
        return r_ref
    p = float(np.mean(period))
    n = max(1, int(round(2.0 * np.pi * r_ref / p)))
    return n * p / (2.0 * np.pi)


def conformal_coords(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                     grid_mode: str,
                     periods: tuple = (None, None, None)):
    """
    ============================================================================
    10) CONFORMAL_COORDS
    Maps the physical Cartesian grid (x, y, z) to the coordinates (u, v, w)
    in which the TPMS equation is evaluated, and gives the signed distance
    to the cylinder / sphere that bounds the part.
    ============================================================================

    PARAMETERS
    ----------
    x, y, z : np.ndarray
        Physical grid from make_grid().
    grid_mode : str
        "Cartesian", "Cylindrical" or "Spherical".
    periods : tuple of 3 (float, np.ndarray or None)
        (px, py, pz), only used to snap the angular coordinate so an integer
        number of cells fits around the axis (None = no snapping).

    RETURNS
    -------
    u, v, w : np.ndarray
        Evaluation coordinates, same shape as x.

    NOTES
    -----
    Centre c = (0, 0, 0), wherever the box is. Axis of the cylinder: the
    z axis (x = y = 0). R = half of the smallest box edge (cylinder: of x and y).
    r_ref = R / 2 (mid-radius), where cells have their nominal size.
    - Cartesian  : u, v, w = x, y, z.
    - Cylindrical: r = sqrt(dx^2 + dy^2), theta = atan2(dy, dx) in (-pi, pi]
                   u = r,  v = L_y * theta,  w = z
                   with L_y = _arc_scale(r_ref, py).
    - Spherical  : r = |x - c|, polar = arccos(dz / r) in [0, pi],
                   azimuth = atan2(dy, dx) in (-pi, pi]
                   u = r,  v = r_ref * polar,  w = L_z * azimuth
                   with L_z = _arc_scale(r_ref, pz).
    - Consequences of the mapping (not bugs): cells are wedge-shaped (their
      tangential size grows linearly with r), and they degenerate on the
      axis r = 0 (cylinder) / on the polar axis and at the centre (sphere),
      where all angles meet in one line / point.
    """
    if grid_mode == "Cartesian":
        return x, y, z

    cx, cy, cz = 0.0, 0.0, 0.0   # centre = origin of the coordinate system, not of the box
    lx = x[-1, 0, 0] - x[0, 0, 0]   # physical box size along each axis
    ly = y[0, -1, 0] - y[0, 0, 0]
    lz = z[0, 0, -1] - z[0, 0, 0]
    dx, dy, dz = x - cx, y - cy, z - cz

    if grid_mode == "Cylindrical":
        # in cylindrical coordinates, the TPMS equation is evaluated in (r, theta, z) instead of (x, y, z).
        # thus the first matrix is "how far away from the axis" (r), 
        # the second is "how far around the axis" (theta), 
        # and the third is "how far along the axis" (z).
        R = 0.5 * min(lx, ly)
        r = np.hypot(dx, dy)
        theta = np.arctan2(dy, dx)
        # L_y is the length along the circumference that corresponds to a full turn (2 pi) 
        # at radius r_ref = 0.5 * R, scaled to fit an integer number of periods.
        L_y = _arc_scale(0.5 * R, periods[1])
        # you return L_y * theta instead of theta because the
        # TPMS equation expects a linear coordinate along the circumference, not an angle.
        return r, L_y * theta, z

    if grid_mode == "Spherical":
        R = 0.5 * min(lx, ly, lz)
        r = np.sqrt(dx**2 + dy**2 + dz**2)
        with np.errstate(invalid="ignore", divide="ignore"):
            polar = np.arccos(np.clip(np.where(r > 0, dz / r, 1.0), -1.0, 1.0))
        azimuth = np.arctan2(dy, dx)
        r_ref = 0.5 * R
        L_z = _arc_scale(r_ref, periods[2])
        return r, r_ref * polar, L_z * azimuth

    raise ValueError(f"Unknown grid mode: {grid_mode}")



def documentation_cyl_and_sphere_systems(mode: str):
    """
    ============================================================================
    DOCUMENTATION_CYL_AND_SPHERE_SYSTEMS
    Returns a string documenting the cylindrical and spherical coordinate
    systems used in the TPMS generator.
    ============================================================================
    PARAMETERS
    ----------
    mode : str
        Either "Cylindrical" or "Spherical", indicating which coordinate system's documentation to return.

    RETURNS
    -------
    none, just a st.info() call with the documentation string.
    """
    if mode == "Cylindrical":
        st.info(
            "In cylindrical coordinates, the TPMS equation is evaluated in (r, theta, z) instead of (x, y, z). "
            "The first matrix is 'how far away from the axis' (r), the second is 'how far around the axis' (theta), "
            "and the third is 'how far along the axis' (z). For example, a gyroid usually calculated as:"
        )
        st.latex(r"\sin\bigg(\frac{2 \pi}{p_x} x\bigg)\cos\bigg(\frac{2 \pi}{p_y} y\bigg) + \sin\bigg(\frac{2 \pi}{p_x} y\bigg)\cos\bigg(\frac{2 \pi}{p_z} z\bigg) + \sin\bigg(\frac{2 \pi}{p_z} z\bigg)\cos\bigg(\frac{2 \pi}{p_x} x\bigg) = 0")
        st.info("which, substituting $x=r$, $y=L_y\\theta$, $z=z$, becomes:")
        st.latex(r"\sin\bigg(\frac{2 \pi}{p_x} r\bigg)\cos\bigg(\frac{2 \pi}{p_y} L_y\theta\bigg) + \sin\bigg(\frac{2 \pi}{p_y} L_y\theta\bigg)\cos\bigg(\frac{2 \pi}{p_z} z\bigg) + \sin\bigg(\frac{2 \pi}{p_z} z\bigg)\cos\bigg(\frac{2 \pi}{p_x} r\bigg) = 0")
        st.latex(r"\text{where } L_y = \frac{n * p_y}{2 \pi} \text{ and } n = \text{round}\bigg(\frac{2 \pi * r_{ref}}{p_y}\bigg)")
        # n = max(1, int(round(2.0 * np.pi * r_ref / p)))
        st.info("Where $r_{ref}$ is the radius of the cylinder inscribed within the box."
        "Meaning that $L_y$ is the coefficient correcting $p_y$"
        "such that an integer number of cells fits around the circumference.")
    elif mode == "Spherical":
        st.info(
            "In spherical coordinates, the TPMS equation is evaluated in (r, polar, azimuth) instead of (x, y, z). "
            "The first matrix is 'how far away from the center' (r), the second is 'the polar angle' (polar), "
            "and the third is 'the azimuthal angle' (azimuth). For example, a gyroid usually calculated as:"
        )
        st.latex(r"\sin\bigg(\frac{2 \pi}{p_x} x\bigg)\cos\bigg(\frac{2 \pi}{p_y} y\bigg) + \sin\bigg(\frac{2 \pi}{p_x} y\bigg)\cos\bigg(\frac{2 \pi}{p_z} z\bigg) + \sin\bigg(\frac{2 \pi}{p_z} z\bigg)\cos\bigg(\frac{2 \pi}{p_x} x\bigg) = 0")
        st.info("which, substituting $x=r$, $y=r_{ref}\\cdot \\theta_{polar}$, $z=L_z\\cdot \\theta_{azimuth}$, becomes:")
        st.latex(r"\sin(r)\cos(r_{ref}\theta_{polar}) + \sin(r_{ref}\theta_{polar})\cos(L_z\theta_{azimuth}) + \sin(L_z\theta_{azimuth})\cos(r) = 0")
        st.latex(r"\text{where } L_z = \frac{n * p_z}{2 \pi} \text{ and } n = \text{round}\bigg(\frac{2 \pi * r_{ref}}{p_z}\bigg)")
        st.info("Where $r_{ref}$ is the radius of the sphere inscribed within the box"
        "Meaning that $L_z$ is the coefficient correcting $p_z$"
        "such that an integer number of cells fits around the azimuthal angle.")
    else: 
        st.error(f"Unknown mode: {mode}. Please choose either 'Cylindrical' or 'Spherical'.")

# =====================================================================
# Smoothing preview: live chart under the "Smoothing factor" slider
# =====================================================================
# Live chart under the "Smoothing factor" slider of 1_Generate_TPMS.py: shows,
# for the current slider value, how much of a surface ripple of a given width
# survives the Taubin smoothing - so the user sees which feature sizes get
# erased and which are kept, instead of guessing what "0.37" means.
#
# The curve uses the SAME (lambda, mu) as the real smoothing, through
# triply.mesh_tools._taubin_coefficients_from_strength, so the chart cannot
# drift away from what mesh_tools.smooth_mesh actually does.
#
# Theory:
#     a ripple that repeats every `width` edges has frequency
#         k = 1 - cos(2*pi / width)
#     and one Taubin pass multiplies its height by
#         f(k) = (1 - lambda*k) * (1 - mu*k)
#     so after N passes, the fraction kept is f(k)**N.
# Assumption: the mesh is modelled locally as a regular chain of vertices with
# equal weights, and one edge ~ one voxel (true right after marching cubes).
# The numbers are therefore a guide, not an exact prediction for a real mesh.

# Must match the values hard-coded in mesh_tools.smooth_mesh().
_PASSBAND_FREQUENCY = 0.1
_MAXIMUM_FREQUENCY = 2.0

# Ripple width (in voxels) whose frequency equals the passband frequency:
# solve 1 - cos(2*pi / width) = passband  ->  width = 2*pi / arccos(1 - passband)
# (= 13.9 voxels for passband = 0.1). Wider ripples are kept unchanged.
_PASSBAND_WIDTH = 2.0 * np.pi / np.arccos(1.0 - _PASSBAND_FREQUENCY)




# =====================================================================
# 11) _compute_kept_fraction
# =====================================================================
def _compute_kept_fraction(ripple_width: np.ndarray,
                           smoothing_factor: float,
                           number_of_passes: int) -> np.ndarray:
    """
    ============================================================================
    11) _COMPUTE_KEPT_FRACTION
    Fraction of a ripple's height that survives `number_of_passes` Taubin
    passes, for each ripple width (in voxels / edges).
    ============================================================================

    PARAMETERS
    ----------
    ripple_width : ndarray
        Ripple wavelengths in edges (>= 2: a 2-edge zig-zag is the finest
        pattern a mesh can carry).
    smoothing_factor : float
        Slider value in [0, 1], mapped to (lambda, mu) exactly as in
        mesh_tools.smooth_mesh().
    number_of_passes : int
        Number of Taubin iterations.

    RETURNS
    -------
    kept_fraction : ndarray
        f(k)**number_of_passes for each width (1 = untouched, 0 = erased).
    """
    lambda_factor, mu_factor = _taubin_coefficients_from_strength(
        strength=smoothing_factor,
        passband_frequency=_PASSBAND_FREQUENCY,
        maximum_frequency=_MAXIMUM_FREQUENCY)

    # frequency of a ripple repeating every `ripple_width` edges (chain model)
    frequency = 1.0 - np.cos(2.0 * np.pi / ripple_width)
    # per-pass gain of that ripple
    gain_per_pass = (1.0 - lambda_factor * frequency) * (1.0 - mu_factor * frequency)
    return gain_per_pass ** number_of_passes


# =====================================================================
# 12) _build_smoothing_figure
# =====================================================================
@st.cache_data(show_spinner=False, max_entries=32)
def _build_smoothing_figure(smoothing_factor: float, number_of_passes: int) -> go.Figure:
    """
    ============================================================================
    12) _BUILD_SMOOTHING_FIGURE
    Pure, cacheable half of render_smoothing_preview: builds the
    "% of the feature kept vs feature width" figure. No st.* widget calls in
    here (only the figure is memoized).
    ============================================================================

    PARAMETERS
    ----------
    smoothing_factor : float
        Slider value in [0, 1].
    number_of_passes : int
        Number of Taubin passes for the "after N passes" curve.

    RETURNS
    -------
    figure : plotly.graph_objects.Figure
    """
    # log-spaced widths: the interesting range is 2-10 voxels, but we want to
    # show that wide features (> ~14 voxels) are left alone
    ripple_width = np.geomspace(2.0, 40.0, 300)
    kept_after_one_pass = 100.0 * _compute_kept_fraction(ripple_width, smoothing_factor, 1)
    kept_after_all_passes = 100.0 * _compute_kept_fraction(ripple_width, smoothing_factor, number_of_passes)

    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=ripple_width, y=kept_after_all_passes, mode="lines", name=f"after {number_of_passes} passes",
        line=dict(width=3),
        hovertemplate="feature width %{x:.1f} voxels<br>%{y:.0f} % kept<extra></extra>"))
    figure.add_trace(go.Scatter(
        x=ripple_width, y=kept_after_one_pass, mode="lines", name="after 1 pass",
        line=dict(width=1.5, dash="dot"),
        hovertemplate="feature width %{x:.1f} voxels<br>%{y:.0f} % kept<extra></extra>"))

    # mark the width above which features are preserved (passband)
    figure.add_vline(x=_PASSBAND_WIDTH, line_dash="dash", line_color="gray")
    # label added separately: on a log axis, annotation x is given in log10 units,
    # which add_vline(annotation_text=...) does not convert (label ends up off-plot)
    figure.add_annotation(x=np.log10(_PASSBAND_WIDTH), y=0.05, xref="x", yref="paper",
                          text=f"wider than ~{_PASSBAND_WIDTH:.0f} voxels: kept",
                          showarrow=False, xanchor="left", xshift=6)

    figure.update_layout(
        height=260,
        margin=dict(l=60, r=10, t=30, b=50),  # room for the axis titles
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0.0),
        # explicit range, in log10 units for a log axis: add_vline() otherwise breaks
        # Plotly's autorange on log axes and squeezes the curves to the left
        xaxis=dict(title="feature width (voxels)", type="log",
                   range=[np.log10(ripple_width[0]), np.log10(ripple_width[-1])],
                   tickvals=[2, 3, 4, 6, 8, 10, 14, 20, 30, 40]),
        yaxis=dict(title="% of the feature kept", range=[0, 105]),
    )
    return figure


# =====================================================================
# 13) render_smoothing_preview
# =====================================================================
def render_smoothing_preview(smoothing_factor: float,
                             number_of_passes: int = 10,
                             key: str = "tpms_smoothing_preview") -> None:
    """
    ============================================================================
    13) RENDER_SMOOTHING_PREVIEW
    Thin, uncached UI wrapper: draws the chart for the current slider value.
    ============================================================================

    PARAMETERS
    ----------
    smoothing_factor : float
        Current value of the "Smoothing factor" slider, in [0, 1].
    number_of_passes : int, optional
        Number of passes for the main curve (default = 10). NOTE: with
        auto-smooth, the real number of passes is chosen by
        mesh_tools.auto_smooth_mesh, so this curve is indicative.
    key : str, optional
        Streamlit element key. Ends with "_preview" so page_state's
        mirror_widget_state() does not save it as user input.
    """
    figure = _build_smoothing_figure(float(smoothing_factor), int(number_of_passes))
    st.plotly_chart(figure, width="stretch", key=key)
    st.caption("How much of a surface feature of each width survives the smoothing. "
               "Small bumps (left) are removed; walls and pores (right) are kept.")
