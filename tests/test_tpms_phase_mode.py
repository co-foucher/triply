"""
Tests for the phase mode ("classical" / "direct") of every built-in TPMS
surface: TPMSModel.set_phase_mode(), the per-class classical/direct/improved block in
each _implicit_field_at(), and saving/loading the mode.

Key check: in "direct" mode, px = x / P (a phase field, in cycles) must give
exactly the same implicit field as "classical" mode with a constant period P.
"""
import numpy as np
import pytest

gyroid_mod = pytest.importorskip("triply.TPMS_classes.tpms_gyroid")
schwartzp_mod = pytest.importorskip("triply.TPMS_classes.tpms_schwartzp")
diamond_mod = pytest.importorskip("triply.TPMS_classes.tpms_diamond")
iwp_mod = pytest.importorskip("triply.TPMS_classes.tpms_iwp")
neovius_mod = pytest.importorskip("triply.TPMS_classes.tpms_neovius")
fischerkochs_mod = pytest.importorskip("triply.TPMS_classes.tpms_fischerkochs")
frd_mod = pytest.importorskip("triply.TPMS_classes.tpms_frd")
lidinoid_mod = pytest.importorskip("triply.TPMS_classes.tpms_lidinoid")
splitp_mod = pytest.importorskip("triply.TPMS_classes.tpms_splitp")

"""
============================================================================
1 - _MODELS : every built-in TPMS class
2 - TestPhaseMode (parametrized across _MODELS)
============================================================================
"""

# ============================================================================
# 1 - _MODELS
# ============================================================================
_MODELS = [
    pytest.param(gyroid_mod.GyroidModel, id="gyroid"),
    pytest.param(schwartzp_mod.SchwartzPModel, id="schwartzp"),
    pytest.param(diamond_mod.DiamondModel, id="diamond"),
    pytest.param(iwp_mod.IWPModel, id="iwp"),
    pytest.param(neovius_mod.NeoviusModel, id="neovius"),
    pytest.param(fischerkochs_mod.FischerKochSModel, id="fischerkochs"),
    pytest.param(frd_mod.FRDModel, id="frd"),
    pytest.param(lidinoid_mod.LidinoidModel, id="lidinoid"),
    pytest.param(splitp_mod.SplitPModel, id="splitp"),
]

PERIODS = (2.0, 2.5, 3.0)


# ============================================================================
# 2 - TestPhaseMode
# ============================================================================
@pytest.mark.parametrize("model_cls", _MODELS)
class TestPhaseMode:

    def test_default_is_classical(self, model_cls, small_grid):
        x, y, z = small_grid
        model = model_cls(x, y, z, *PERIODS, 0.5)
        assert model_cls.PHASE_MODE == "classical"
        assert getattr(model, "phase_mode", model.PHASE_MODE) == "classical"

    def test_direct_matches_classical_for_constant_period(self, model_cls, small_grid):
        """px = x / P in direct mode must equal a constant period P in classical mode."""
        x, y, z = small_grid
        px, py, pz = PERIODS
        classical = model_cls(x, y, z, px, py, pz, 0.5)._implicit_field()

        direct_model = model_cls(x, y, z, x / px, y / py, z / pz, 0.5)
        direct_model.set_phase_mode("direct")
        direct = direct_model._implicit_field()

        np.testing.assert_allclose(direct, classical, atol=1e-10)

    def test_direct_rejects_scalar_phases(self, model_cls, small_grid):
        """A plain float has no .shape: must give a clear ValueError, not an AttributeError."""
        x, y, z = small_grid
        model = model_cls(x, y, z, *PERIODS, 0.5)
        model.set_phase_mode("direct")
        with pytest.raises(ValueError, match="Direct mode requires"):
            model._implicit_field()

    def test_improved_constant_period_matches_classical(self, model_cls, small_grid):
        """Constant period: improved phase is (x - centre) / P, the classical field shifted by centre / P."""
        x, y, z = small_grid
        px, py, pz = PERIODS
        improved_model = model_cls(x, y, z, px, py, pz, 0.5)
        improved_model.set_phase_mode("improved")
        improved = improved_model._implicit_field()
        centre = 0.5 * (x.min() + x.max())        # same centre on all three axes for small_grid
        expected = model_cls(x - centre, y - centre, z - centre, px, py, pz, 0.5)._implicit_field()
        np.testing.assert_allclose(improved, expected, atol=1e-10)

    def test_improved_graded_period(self, model_cls, small_grid):
        """p(x) = a + b*x: phase = ln((a + b*x) / (a + b*centre)) / b, by function (quadrature) and by grid array (trapezoid)."""
        x, y, z = small_grid
        a, b = 2.0, 0.3
        centre = 0.5 * (x.min() + x.max())
        exact = np.log((a + b * x) / (a + b * centre)) / b

        model = model_cls(x, y, z, 5.0, 5.0, 5.0, 0.5)
        model.set_point_function("px", lambda X, Y, Z: a + b * X)
        model.set_phase_mode("improved")
        np.testing.assert_allclose(model._improved_phase("px", x, y, z), exact, atol=1e-10)
        model._implicit_field()   # full equation runs

        grid_model = model_cls(x, y, z, a + b * x, 5.0, 5.0, 0.5)
        grid_model.set_phase_mode("improved")
        np.testing.assert_allclose(grid_model._improved_phase("px", x, y, z), exact, atol=5e-3)

    def test_improved_rejects_non_positive_period(self, model_cls, small_grid):
        x, y, z = small_grid
        model = model_cls(x, y, z, -1.0, 5.0, 5.0, 0.5)
        model.set_phase_mode("improved")
        with pytest.raises(ValueError, match="must be > 0"):
            model._implicit_field()

    def test_unknown_mode_rejected(self, model_cls, small_grid):
        x, y, z = small_grid
        model = model_cls(x, y, z, *PERIODS, 0.5)
        with pytest.raises(ValueError, match="Unknown phase mode"):
            model.set_phase_mode("drect")
        # bypassing set_phase_mode() is still caught when the field is computed
        model.phase_mode = "drect"
        with pytest.raises(ValueError, match="Unknown mode"):
            model._implicit_field()

    def test_save_load_keeps_phase_mode(self, model_cls, small_grid, tmp_path):
        x, y, z = small_grid
        model = model_cls(x, y, z, x / 2.0, y / 2.0, z / 2.0, 0.5)
        model.set_phase_mode("direct")
        model.compute_density_field(mode="band")
        outfile = tmp_path / "model.npz"
        model.save(str(outfile))

        loaded = model_cls.load(str(outfile))
        assert loaded.phase_mode == "direct"
        np.testing.assert_allclose(loaded._implicit_field(), model._implicit_field(), atol=1e-10)
