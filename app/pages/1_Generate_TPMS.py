# triply: design, meshing, simulation and CT analysis of TPMS structures
# Copyright (C) 2026, Empa, Laboratory for High Performance Ceramics (201), Corentin Foucher
# SPDX-License-Identifier: MIT

"""
Generate a TPMS structure: pick a built-in surface type or paste a custom
equation, set periods/thickness/resolution/mesh options, preview the
result, and export an STL.

STATUS: functional.

SESSION-STATE KEYS
------------------
Every widget key of this page starts with "tpms_". {x} is x, y or z. Keys
marked (derived) are built by a shared component from the key or
key_prefix passed to it; they don't appear literally in this file.

Grid parameters (page)
    tpms_resolution                       slider         grid resolution
    tpms_adaptive_resolution              toggle         adaptive resolution on/off
    tpms_number_of_subdivisions           number_input   number of refinement steps (adaptive resolution)
    tpms_size_x, tpms_size_y, tpms_size_z number_input   grid size

Implicit field (page + tpms_source_panel.render_period_input)
    tpms_implicit_field_source            radio          "Built-in type" / "Custom equation" / "Import from file"
    tpms_type_name                        selectbox      built-in surface
    tpms_phase_mode                       segmented      "Classical" / "Direct" / "Improved" period definition (Cartesian only)
    tpms_period_{x}_source                segmented      "Constant" / "Custom" / "Import"
    tpms_p{x}                             number_input   constant period
    tpms_period_{x}_eq_text               text_area      custom period equation   (derived, render_equation_input)
    tpms_period_{x}_eq_preview            chart          its preview              (derived)
    tpms_period_{x}_matrix_path           plain state    imported period file     (browse_file, small_ui: no text box)
    tpms_phase_{x}_source / _eq_text / _eq_preview / _matrix_path   same as tpms_period_{x}_*, for the phase in "Direct" mode
    tpms_custom_equation_text             text_area      custom implicit equation (derived, render_equation_input)
    tpms_custom_equation_preview          chart          its preview              (derived)
    tpms_field_matrix_path                text_input     imported implicit field  (browse_file)

Density field (tpms_source_panel)
    tpms_field_mode                       selectbox      Distance / Signed / Signed (inverted) / Band
    tpms_threshold_source                 segmented      "Constant" / "Custom equation" / "Import from file"
    tpms_threshold                        number_input   constant threshold
    tpms_threshold_eq_text / _preview     text_area / chart   custom threshold   (derived)
    tpms_threshold_matrix_path            text_input     imported threshold      (browse_file)
    tpms_thickness_source                 segmented      "Constant" / "Custom equation" / "Import from file"
    tpms_thickness                        number_input   constant thickness
    tpms_thickness_eq_text / _preview     text_area / chart   custom thickness   (derived)
    tpms_thickness_matrix_path            text_input     imported thickness      (browse_file)

Baseplates and combine (page)
    tpms_add_baseplate                    checkbox       baseplates on/off
    tpms_baseplate_thickness              number_input   baseplate thickness
    tpms_combine_with_geometry            checkbox       combine on/off
    tpms_combined_geometry_path           text_input     STL / .npy to combine   (browse_file)
    tpms_combination_type                 selectbox      Intersection / Union / Substraction

Mesh parameters (page)
    tpms_auto_smooth                      checkbox       auto-smooth on/off
    tpms_smoothing_factor                 slider         smoothing factor
    tpms_number_of_smoothing_passes       slider         number of smoothing passes
    tpms_simplification_factor            slider         fraction of faces kept
    tpms_max_faces                        checkbox       limit faces on/off
    tpms_max_faces_count                  number_input   maximum faces

Previews and export (page)
    tpms_implicit_field_preview_orientation   selectbox  slice orientation (derived, render_field_slice)
    tpms_threshold_field_preview_orientation  selectbox  idem, threshold field shown when not constant
    tpms_thickness_field_preview_orientation  selectbox  idem, thickness field shown when not constant
    tpms_*_field_preview_fieldfig             chart      the three slice views   (derived)
    tpms_mesh_colorscale                      selectbox  mesh colouring (derived, render_mesh_preview)
    tpms_combined_geometry_colorscale         selectbox  idem, preview of the geometry to combine
    tpms_mesh_meshfig, tpms_combined_geometry_meshfig   chart   the two mesh previews (derived)
    tpms_file_name                            text_input output file name
    (the Generate and Export buttons have no key)

Keys added by every browse_file(key=K) (file_picker)
    K_browse_btn                          button         "Browse..."
    K_browse_error                        plain state    last dialog error, if any

Plain (non-widget) state, set by generate_ui_tpms() (tpms_source_panel)
    current_model                         the last generated TPMSModel (initialized by app.state.init_state)
    current_field_range                   (min, max) of its implicit field, for the slice colour scale
"""
# Repo root isn't on sys.path by default - add it before importing anything
# under `app.*`. Inlined in every entry point rather than a shared import,
# because importing a shared helper would already need the repo root on
# sys.path (see the same comment in app/Home.py). parents[2] = repo root.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dataclasses import dataclass
from typing import Callable, Optional, Union

import numpy as np
import streamlit as st

from app.components.branding import PAGE_ICON

st.set_page_config(page_title="Generate TPMS", page_icon=PAGE_ICON, layout="wide")

# Heavy imports (mesh/vtk/plotly/sympy stack, pulled in transitively via
# triply.TPMS_classes) live behind a spinner so the page shows
# something immediately instead of appearing frozen on first load. Cached
# after the first import - see src/triply/__init__.py.
with st.spinner("Loading triply toolkit..."):
    from triply.TPMS_classes import (
        GyroidModel, SchwartzPModel, DiamondModel, IWPModel, NeoviusModel,
        FischerKochSModel, FRDModel, LidinoidModel, SplitPModel,
    )

    from app.state import init_state, get_output_dir
    from app.components.page_state import restore_widget_state, mirror_widget_state, render_state_io
    from app.components.equation_input import render_equation_input
    from app.components.mesh_preview import render_mesh_preview
    from app.components.field_view import render_field_slice
    from app.components.file_picker import browse_file, browse_directory
    from app.components.import_TPMS_files import import_matrix_from_file
    from app.components.documentation import generate_TPMS_doc

init_state()
# put back the tpms_ widget values Streamlit dropped while the user was on
# another page (see app.components.page_state); must run before any widget is created
restore_widget_state("tpms_")

# Keys of the tpms_ prefix that must not be saved by mirror_widget_state():
# charts hold selection state, not user input (buttons are skipped by
# app.components.page_state itself).
TPMS_NOT_MIRRORED_SUFFIXES = ("_preview", "_fieldfig", "_meshfig")

# ============================================================
# ============== define internal variables ===================
# ============================================================

# ---- Built-in TPMS types (label -> class) ------
BUILTIN_TYPES = {
    "Gyroid": GyroidModel,
    "Schwartz P": SchwartzPModel,
    "Diamond": DiamondModel,
    "I-WP": IWPModel,
    "Neovius": NeoviusModel,
    "Fischer-Koch S": FischerKochSModel,
    "F-RD": FRDModel,
    "Lidinoid": LidinoidModel,
    "Split-P": SplitPModel,
}


# ---- Field modes (label -> TPMSModel.compute_density_field(mode=...) argument) ----
from app.components.tpms_source_panel import (
    _adapt_resolution,
    conformal_coords,
    render_field_mode,
    render_threshold,
    render_thickness,
    load_STL,
    generate_ui_tpms,
    pad_to_square,
    render_period_input,
    make_grid,
    documentation_cyl_and_sphere_systems,
    render_smoothing_preview,
)

#dataclasses is a decorator from Python's standard library that turns a plain class into a lightweight data container: 
# with just type-annotated attributes and default values, it generates __init__, __repr__, and __eq__ for you. 
@dataclass
class TPMSParams:
    """
    ============================================================================
    TPMSPARAMS
    Bundles every generation setting the "Generate" button and
    generate_ui_tpms() need, including the per-source-only inputs
    (periods px/py/pz, type_name, custom_equation, ...) that only one
    "Surface" branch at a time fills in. All of it lives on this one
    object - and is mutated in place, never reassigned - because
    _make_user_define_parameters() is an @st.fragment: a fragment-only
    rerun only re-executes that function, so a plain local variable set
    there would never reach the rest of the script.
    ============================================================================
    """
    # ----- grid parameters -----
    size_x: float = 10.0
    size_y: float = 10.0
    size_z: float = 10.0
    adaptive_resolution: bool = False
    number_of_subdivisions: int = 1
    origin_x: float = 0.0
    origin_y: float = 0.0
    origin_z: float = 0.0
    resolution: int = 64
    grid_mode: str = "Cartesian"
    x: np.ndarray = None
    y: np.ndarray = None
    z: np.ndarray = None
    u: np.ndarray = None
    v: np.ndarray = None
    w: np.ndarray = None
    # ----- implicit field definition -----
    implicit_field_source: str = "Built-in type"
    type_name: str = "Gyroid"
    px: Union[float, np.ndarray] = 5.0
    py: Union[float, np.ndarray] = 5.0
    pz: Union[float, np.ndarray] = 5.0
    phase_mode: str = "classical"              # "classical"/"improved": px/py/pz are periods; "direct": phase fields in cycles
    px_function: Optional[Callable] = None     # period as a function of position ("Custom" source only), for adaptive meshing
    py_function: Optional[Callable] = None
    pz_function: Optional[Callable] = None
    custom_equation: str = None
    field: np.ndarray = None
    # ----- solid definition -----
    field_mode: str = "Threshold"
    threshold: Union[float, np.ndarray] = 0.0
    thickness: Union[float, np.ndarray] = 1.0
    threshold_function: Optional[Callable] = None   # threshold as a function of position ("Custom equation" source only), for adaptive meshing
    thickness_function: Optional[Callable] = None   # thickness as a function of position ("Custom equation" source only), for adaptive meshing
    # ----- baseplate -----
    baseplate_thickness: float = 0.0
    # ----- combine with geometry -----
    geometry: np.ndarray = None
    combination_type: str = None
    geometry_verts: np.ndarray = None
    geometry_faces: np.ndarray = None
    # ----- mesh parameters -----
    simplification_factor: float = 0.9
    max_faces: bool = False
    max_faces_count: int = 100000
    auto_smooth: bool = True
    number_of_smoothing_passes:int = 10
    smoothing_factor: float = 0.9


# ============================================================
# ============== define internal functions ===================
# ============================================================



# ============================================================
# ===================== Start Page ===========================
# ============================================================
st.title("Generate a TPMS structure")

generate_TPMS_doc()  # render the "How it works" explainer, cached so it doesn't re-run every rerun
# save / load this page's settings to <output folder>/sessions_saves/ (see app.components.page_state)
render_state_io("tpms_", exclude_suffixes=TPMS_NOT_MIRRORED_SUFFIXES)

col_params, col_preview = st.columns([1.4, 1])

# ==========================================================
# ============== user defined parameters ===================
# ==========================================================
params = TPMSParams()  # fresh instance every full rerun, filled with dataclass
                        # defaults. Each widget below overwrites its own field with
                        # its actual current value. This only works because every
                        # widget has an explicit, stable key= - without one, passing
                        # a changing `value=params.xxx` as the widget's default makes
                        # Streamlit treat it as a new widget each rerun and reset it
                        # to that default, discarding whatever the user had set.

@st.fragment
def _make_user_define_parameters(params: TPMSParams):
    # ------ grid parameters ------
    st.subheader("Grid parameters")
    params.resolution = st.slider(
        "Grid resolution (per axis)", 16, 500, params.resolution, step=8,
        key="tpms_resolution",
        help="Higher = finer surface but slower generation. Start low (~48-64) while iterating.",
    )
    # ------ adaptive resolution: toggle and number of subdivisions side by side ------
    col_adaptive, col_subdivisions = st.columns(2, vertical_alignment="bottom")
    with col_adaptive:
        params.adaptive_resolution = st.toggle(
            "Adaptive resolution", value=False, key="tpms_adaptive_resolution",
            help="Refine the grid only around the surface: the grid resolution above becomes the coarse grid, "
                 "and the cells containing the surface are halved 'Number of subdivisions' times. "
                 "Not compatible with the Distance field mode.")
    with col_subdivisions:
        # greyed out (but kept visible) while adaptive resolution is off
        params.number_of_subdivisions = st.number_input(
            "Number of subdivisions", min_value=1, max_value=5, value=1, step=1,
            key="tpms_number_of_subdivisions",
            disabled=not params.adaptive_resolution)
    params.grid_mode = st.segmented_control(
        "Grid mode", ["Cartesian", "Cylindrical", "Spherical"],
        default=params.grid_mode,
        key="tpms_grid_mode",
        help="Coordinates the TPMS equation is evaluated in. Choose one for more info.",
    ) or "Cartesian"   # segmented_control returns None if the user deselects
    if params.grid_mode != "Cartesian":
        documentation_cyl_and_sphere_systems(mode=params.grid_mode)
    d1, d2, d3 = st.columns(3)
    params.size_x = d1.number_input("Size X", value=params.size_x, min_value=0.01, key="tpms_size_x")
    params.size_y = d2.number_input("Size Y", value=params.size_y, min_value=0.01, key="tpms_size_y")
    params.size_z = d3.number_input("Size Z", value=params.size_z, min_value=0.01, key="tpms_size_z")
    h1, h2, h3 = st.columns(3)
    params.origin_x = h1.number_input("origin X", value=params.origin_x, key="tpms_origin_x")
    params.origin_y = h2.number_input("origin Y", value=params.origin_y, key="tpms_origin_y")
    params.origin_z = h3.number_input("origin Z", value=params.origin_z, key="tpms_origin_z")
    params.x, params.y, params.z = make_grid(size_x = params.size_x, size_y = params.size_y, size_z = params.size_z, 
                                             resolution = params.resolution,
                                             origin_x = params.origin_x, origin_y = params.origin_y, origin_z = params.origin_z)
    if params.implicit_field_source == "Built-in type" and st.session_state.get("tpms_phase_mode", "Classical") != "Direct":
        period_around_axis_y = st.session_state.get("tpms_py", 5.0)     # .get allows you to set a default value: on the first run, tpmy_py is not yet in session_state
        period_around_axis_z = st.session_state.get("tpms_pz", 5.0)
        periods_for_rounding = (None, period_around_axis_y, period_around_axis_z)
    else:
        periods_for_rounding = (None, None, None)
    params.u, params.v, params.w = conformal_coords(
        params.x, params.y, params.z, params.grid_mode, periods_for_rounding)
    st.divider()

    # ------ Implcit field definition ------
    st.subheader("Implicit field definition")
    params.implicit_field_source = st.radio("Source", ["Built-in type", "Custom equation", "Import from file"], horizontal=True, key="tpms_implicit_field_source")
    if params.implicit_field_source == "Built-in type":
        params.type_name = st.selectbox("TPMS type", list(BUILTIN_TYPES.keys()), key="tpms_type_name")
        # ------ period definition: classical (periods) or direct (phase fields) ------
        if params.grid_mode == "Cartesian":
            phase_mode_label = st.segmented_control(
                "Period definition", ["Classical", "Direct", "Improved"],
                default="Classical",
                key="tpms_phase_mode",
                help="Classical: give a period per axis, the equation uses sin(2\u03c0/P\u00b7x). "
                     "Direct: give a phase field per axis (in cycles), the equation uses sin(2\u03c0\u00b7phase). "
                     "Direct lets you grade the cell size without the distortions of a varying period. "
                     "Improved: give a period per axis, like Classical, but it is integrated along its axis "
                     "(sin(2\u03c0\u00b7\u222bdx/P)), so the local cell size is exactly the period you give.",
            ) or "Classical"   # segmented_control returns None if the user deselects
        else:
            phase_mode_label = "Classical"
            st.caption("Period definition: Classical (Direct and Improved are only available with the Cartesian grid).")
        params.phase_mode = phase_mode_label.lower()
        c1, c2, c3 = st.columns(3)
        with c1:
            params.px, params.px_function = render_period_input(axis = 'X', params = params, disable_complex_options=False)
        with c2:
            to_disable = params.grid_mode != "Cartesian"
            params.py, params.py_function = render_period_input(axis = 'Y', params = params, disable_complex_options=to_disable)
        with c3:
            to_disable = params.grid_mode == "Spherical"
            params.pz, params.pz_function = render_period_input(axis = 'Z', params = params, disable_complex_options=to_disable)

    elif params.implicit_field_source == "Custom equation":
        params.custom_equation = render_equation_input(label="Custom implicit surface", size_x=params.size_x, size_y=params.size_y, size_z=params.size_z, key_prefix="tpms_custom_equation")
    elif params.implicit_field_source == "Import from file":
        browse_file(key = "tpms_field_matrix_path",
            title="Select a matrix file",
            filetypes=[("Numpy files", "*.npy"), ("CSV files", "*.csv"), ("All files", "*.*")],)
        params.field = import_matrix_from_file(file_path = st.session_state["tpms_field_matrix_path"])
        if params.field is not None :
            params.field = _adapt_resolution(params.field, params)


    st.divider()
    # ------ density_field field definition ------
    st.subheader("Density Field Definition")
    params.field_mode = render_field_mode()
    params.threshold, params.threshold_function = render_threshold(params.field_mode, params=params)
    params.thickness, params.thickness_function = render_thickness(params.field_mode, params=params)

    st.divider()
    # ----- add baseplate ------
    col_1, col_2 = st.columns([1, 15], vertical_alignment="bottom")
    with col_1:
        add_baseplate = st.checkbox(" ", value=False, key="tpms_add_baseplate")
    with col_2:
        st.subheader("Baseplates")
    if add_baseplate:
        params.baseplate_thickness = st.number_input("Baseplate thickness (0 = none)", value=params.baseplate_thickness, min_value=0.0, key="tpms_baseplate_thickness")
    st.divider()

    # ----- Combine with geometry ------
    col_1, col_2 = st.columns([1, 15], vertical_alignment="bottom")
    with col_1:
        combine_with_geometry = st.checkbox(" ", value=False, key="tpms_combine_with_geometry")
    with col_2:
        st.subheader("Combine with existing geometry")
    if combine_with_geometry:
        browse_file(key = "tpms_combined_geometry_path",
            title="Select a matrix file",
            filetypes=[("STL files", "*.stl"), ("Numpy files", "*.npy"), ("All files", "*.*")],)
        if '.npy' in st.session_state["tpms_combined_geometry_path"]:
            params.geometry = import_matrix_from_file(file_path = st.session_state["tpms_combined_geometry_path"])
            params.geometry = pad_to_square(params.geometry)
            params.geometry_verts = None
            params.geometry_faces = None
        elif '.stl' in st.session_state["tpms_combined_geometry_path"]:
            from triply.mesh_tools import matrix_from_mesh
            params.geometry_verts, params.geometry_faces = load_STL(st.session_state["tpms_combined_geometry_path"])
            _,_,_, params.geometry = matrix_from_mesh(params.geometry_verts, params.geometry_faces, params.resolution)
            params.geometry = pad_to_square(params.geometry)
        else:
            st.error("Please select a valid .npy or .stl file for the geometry.")
            params.geometry_verts = None
            params.geometry_faces = None
        params.combination_type = st.selectbox("Combination type", ["Intersection", "Union", "Substraction"], key="tpms_combination_type")

    st.divider()
    # ----- mesh parameters ------
    #smoothing
    st.subheader("Mesh parameters")
    col_1, col_2 = st.columns([1, 4])
    with col_1:
        params.auto_smooth = st.toggle("Auto-smooth mesh", value=params.auto_smooth,
                key="tpms_auto_smooth",
                help="On: the number of smoothing passes is chosen automatically. ")
    with col_2:
        params.number_of_smoothing_passes = st.slider(
            "smoothing passes", min_value=1, max_value=100, value=params.number_of_smoothing_passes, step=1,
            key="tpms_number_of_smoothing_passes",
            disabled = params.auto_smooth)
    params.smoothing_factor = st.slider(
        "Smoothing factor", 0.0, 1.0, params.smoothing_factor, step=0.01,
        key="tpms_smoothing_factor",
        help=("Removes the small, voxel-sized roughness left by meshing, "
            "without shrinking the part.\n\n"
            "- **0**: no smoothing.\n"
            "- **0.25**: light, removes only the finest grain (2-3 voxels wide).\n"
            "- **0.5**: medium, also softens bumps about 4 voxels wide.\n"
            "- **1**: strongest, also rounds off details about 4-6 voxels wide.\n\n"
            "Shapes wider than about 14 voxels (walls, pores, overall size) "
            "are never changed, whatever the value. "
            "If thin or sharp details look washed out, lower the value."),
        )   
        # live chart: which feature widths this smoothing factor removes / keeps
    render_smoothing_preview(params.smoothing_factor, number_of_passes=params.number_of_smoothing_passes)
    # simplification
    params.simplification_factor = st.slider(
        "Mesh simplification (fraction of faces kept)", 0.1, 1.0, params.simplification_factor,
        key="tpms_simplification_factor",
        help="Passed to TPMSModel.simplify_mesh(target_faces=...).",)
    params.max_faces = st.checkbox("Limit maximum faces", value=params.max_faces,
        key="tpms_max_faces",
        help="If checked, the mesh is simplified to a maximum number of faces.")
    if params.max_faces:
        params.max_faces_count = st.number_input(
            "Maximum faces", value=params.max_faces_count, min_value=1,
            key="tpms_max_faces_count",
            help="If 'Limit maximum faces' is checked, the mesh is simplified to this many faces.",)
    
    # save the widget values here too: a change inside this @st.fragment
    # reruns only the fragment, so the call at the end of the page is not reached
    mirror_widget_state("tpms_", exclude_suffixes=TPMS_NOT_MIRRORED_SUFFIXES)
    return params

with col_params:
    params = _make_user_define_parameters(params=params)
    # ----- generate button ------
    generate = st.button(
        "Generate", type="primary",
        disabled=(params.implicit_field_source == "Custom equation" and params.custom_equation is None),)


if params.geometry_verts is not None and params.geometry_faces is not None:
    with col_preview:
        st.subheader("combined geometry preview")
        render_mesh_preview(params.geometry_faces, params.geometry_verts, key="tpms_combined_geometry")


# ==========================================================
# ===================== generate TPMS ======================
# ==========================================================
if generate:
    generate_ui_tpms(
        params=params,
        BUILTIN_TYPES=BUILTIN_TYPES,
    )

model = st.session_state.get("current_model")


# ==========================================================
# =================== preview section ======================
# ==========================================================
with col_preview:
    st.subheader("IMPLICIT Field (2D slice)")
    if model is not None and model.implicit_field is not None:
        render_field_slice(
            model.implicit_field, model.x, model.y, model.z, key="tpms_implicit_field_preview",
            value_range=st.session_state.get("current_field_range"),
        )
        if not isinstance(params.threshold, float) and not isinstance(params.threshold, tuple):
            st.subheader("Complex Threshold Field (2D slice)")
            render_field_slice(
                params.threshold, model.x, model.y, model.z, key="tpms_threshold_field_preview",
            )
        if not isinstance(params.thickness, float) and not isinstance(params.thickness, tuple):
            st.subheader("Complex Thickness Field (2D slice)")
            render_field_slice(
                params.thickness, model.x, model.y, model.z, key="tpms_thickness_field_preview",
        )
    else:
        st.info("Compute a field first to see the 2D slice view.")

    
    st.subheader("Mesh preview")
    if model is not None and model.faces is not None:
        render_mesh_preview(model.faces, model.verts, key="tpms_mesh")
    else:
        st.info("Set parameters and click Generate.")



# ==========================================================
# ================ save outputs section ====================
# ==========================================================
# Each exporter writes one file and returns (status, message), where status is
# the Streamlit function used to report it: "success", "warning" or "error".
# Plain functions keep the buttons one-liners and let "Export all" call all three.

def _export_stl(model, name):
    out_path = get_output_dir() / name
    model.export_stl(str(out_path))
    model.save_mesh_preview(str(out_path))  # keep an .html alongside the .stl, picked up by the Library page
    return "success", f"Saved {out_path}.stl (+ preview .html)"


def _export_implicit_field(model, name):
    if model.implicit_field is None:
        return "warning", "No implicit field to export."
    out_path = get_output_dir() / f"{name}.npy"
    np.save(out_path, model.implicit_field)
    return "success", f"Saved {out_path}"


def _export_thickness_field(model, name):
    thickness = model.thickness
    out_path = get_output_dir() / f"{name}_thickness.npy"
    if thickness is None:
        return "error", "No thickness field to export."
    if isinstance(thickness, float):
        np.save(out_path, np.array([thickness]))  # constant thickness, saved as a 1-element array
        return "warning", f"Thickness is constant ({thickness}), saved as a 1-element array: {out_path}"
    if isinstance(thickness, np.ndarray) and thickness.ndim == 3:
        np.save(out_path, thickness)
        return "success", f"Saved {out_path}"
    return "error", "Thickness field is not a valid 3D array, nothing saved."

def _export_density_field(model, name):
    """
    ============================================================================
    _EXPORT_DENSITY_FIELD
    Saves the occupancy of the density field (the grid that marching cubes
    turned into the mesh) as <output folder>/<name>_density.npy: uint8,
    1 where density_field > 0 (solid), 0 elsewhere. Not the field values.

    This is the field *after* any geometry combination (union / intersection /
    subtraction), because generate_ui_tpms() edits model.density_field in place.
    The mesh is its density = 0 iso-surface: solid where density > 0.
    ============================================================================

    PARAMETERS
    ----------
    model : TPMSModel
        The generated model.
    name : str
        File name, without "_density.npy".

    RETURNS
    -------
    status, message : str
        ("success", "Saved <path>"), or ("warning", "No density field to export.")
        if the model has no density field.
    """
    if model.density_field is None:
        return "warning", "No density field to export."
    out_path = get_output_dir() / f"{name}_density.npy"
    is_solid = model.density_field > 0
    occupancy = is_solid.astype(np.uint8)
    np.save(out_path, occupancy)
    return "success", f"Saved {out_path}"


# Full page width, below the two columns
st.divider()
st.subheader("Export")
if model is not None and model.faces is not None:
    with st.container(border=True):
        name = st.text_input("File name", value="my_tpms", key="tpms_file_name",
                             help=f"Files are written to {get_output_dir()}")
        col_stl, col_field, col_density, col_thickness, col_all = st.columns(5)
        exporters = []  # what the clicked button asks for (at most one button is clicked per rerun)
        if col_stl.button("STL mesh", icon=":material/deployed_code:", width="stretch"):
            exporters = [_export_stl]
        if col_field.button("Implicit field (.npy)", icon=":material/grid_on:", width="stretch",
                            help="The raw TPMS function F (e.g. sin(X)cos(Y) + ...) on the grid, "
                                "before the field mode, threshold, thickness and any geometry combination."):
            exporters = [_export_implicit_field]
        if col_density.button("Density field (.npy)", icon=":material/blur_on:", width="stretch",
                              help="The field the mesh was extracted from (solid = 1, void = 0), "
                                   "after any geometry combination."):
            exporters = [_export_density_field]
        if col_thickness.button("Thickness field (.npy)", icon=":material/line_weight:", width="stretch"):
            exporters = [_export_thickness_field]
        if col_all.button("Export all", type="primary", icon=":material/download:", width="stretch"):
            exporters = [_export_stl, _export_implicit_field, _export_density_field, _export_thickness_field]
        for exporter in exporters:
            status, message = exporter(model, name)
            getattr(st, status)(message)  # e.g. st.success(message)
else:
    st.info("Set parameters and click Generate.")

# save every tpms_ widget value so the page comes back as it was left (see app.components.page_state)
mirror_widget_state("tpms_", exclude_suffixes=TPMS_NOT_MIRRORED_SUFFIXES)
