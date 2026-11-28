import pytest
import imaging.marbling as mod

CASES = [
    ("mrb_pigment_substep", (1,)),
    ("mrb_flow_field", (1,)),
    ("mrb_layer_generation", (1,)),
    ("mrb_paper_sync", (1,)),
    ("mrb_capture_frame", (1,)),
    ("mrb_pattern_seed", (1,)),
    ("mrb_marbling_graph", (1,)),
    ("load_marbling", (1,)),
    ("build_marbling", (1,)),
    ("render_marbling", (1,)),
    ("validate_marbling", (1,)),
    ("metrics_marbling", (1,)),
    ("audit_marbling", (1,)),
    ("fallback_marbling", (1,)),
    ("determinism_marbling", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
