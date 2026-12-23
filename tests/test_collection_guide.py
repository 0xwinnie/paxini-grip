import numpy as np
import pytest

from paxini_grip.rerun_ui import _zone_centers, _bread_guide_mesh, CollectionGuide
from paxini_grip.voxel_map import ColumnCarvingBreadMap


@pytest.mark.parametrize("length,width", [(100, 100), (230, 50), (50, 200)])
def test_zones_use_real_mesh_vertices(length, width):
    bread = ColumnCarvingBreadMap(length_mm=length, width_mm=width)
    vertices, _, _ = bread.to_deformable_mesh()
    top = vertices[:len(bread.columns)]
    centers = _zone_centers(top, 5)
    assert len(np.unique(centers, axis=0)) == 5
    assert {tuple(p) for p in centers} <= {tuple(p) for p in top}
    if length > width:
        assert np.all(np.diff(centers[:, 0]) > 0)
    elif width > length:
        assert np.all(np.diff(centers[:, 1]) < 0)
    else:
        assert np.linalg.norm(centers[2, :2] - [50, 0]) < 5


def test_no_detection_no_guide():
    assert _bread_guide_mesh(None, "toast", 5) is None


def test_repeat_zero_and_final_frame():
    rr = pytest.importorskip("rerun")
    pytest.importorskip("PIL")
    if not hasattr(rr, "Viewer"):
        pytest.skip("Interactive viewer SDK required")
    with rr.RecordingStream("collection-guide-test") as recording:
        sink = recording.memory_recording()
        g = CollectionGuide(rr, [("Index-Tip", "index")], "toast", 5, 4, True)
        g.paint(19, "Pinch corner")
        previous = g.buttons["zero"]
        g.button("zero", "Hold still", False)
        g.events.put(previous)
        assert g.poll() is None
        g.button("zero", "Zero / hands off")
        assert g.buttons["zero"] != previous
        g.events.put(g.buttons["zero"])
        assert g.poll() == "zero"
        g.paint(20, "")
        assert g.last[0] == 20
        assert g.disabled == {"scan"}
        assert not g.accepts(True)
        next_button = g.buttons["zero"]
        g.events.put(next_button)
        assert g.poll() == "next"
        g.reset_sample()
        g.paint(0, "Center")
        assert g.last[0] == 0 and g.phase == "waiting" and not g.disabled
        assert g.mesh is None and not g.detected_name and not g.accepts(True)
        g.events.put(next_button)
        assert g.poll() is None
        g.events.put(g.buttons["zero"])
        assert g.poll() == "zero"
        with pytest.raises(RuntimeError):
            g.reset_sample()
        assert sink.num_msgs() > 0


def test_scan_gate_no_early_mesh_or_capture():
    from paxini_grip.vision_vlm import BreadVisionDetection, verify_collection_bread
    from dataclasses import replace

    rr = pytest.importorskip("rerun")
    pytest.importorskip("PIL")
    if not hasattr(rr, "Viewer"):
        pytest.skip("Interactive viewer SDK required")
    bun = BreadVisionDetection(True, "Soft Roll", .95, (1, 2, 33, 34), "", True,
                               source="gemini", silhouette_mask=np.ones((32, 32), dtype=np.uint8),
                               est_size_mm=(90, 80, 40))
    with rr.RecordingStream("scan-gate-test") as recording:
        sink = recording.memory_recording()
        g = CollectionGuide(rr, [("Index-Tip", "index")], "toast", 5, 4, True)
        assert set(g.buttons) == {"zero", "scan"}
        g.paint(0, "Squeeze")
        assert not g.accepts(True) and g.mesh is None
        for det in (None, replace(bun, has_bread=False), replace(bun, source="opencv"),
                    replace(bun, confidence=.42)):
            g.phase = "scanning"
            reason = verify_collection_bread(det)
            assert reason
            g.scan_results.put((det, reason))
            g.finish_scan()
            assert g.phase == "waiting" and g.mesh is None and not g.accepts(False)
        g.phase = "scanning"
        g.scan_results.put((bun, verify_collection_bread(bun)))
        g.finish_scan()
        assert g.mesh is not None and g.phase == "release"
        assert g.label == "fresh_soft_bun" and g.detected_name == "Soft Roll"
        assert not g.accepts(True)
        assert not g.accepts(True)
        assert g.accepts(False)
        g.scan(None)
        assert g.mesh is None and not g.accepts(False)
        g.phase = "scanning"
        g.scan_results.put((bun, ""))
        g.finish_scan()
        assert g.accepts(False) and g.phase == "active"
        assert sink.num_msgs() > 0

@pytest.mark.parametrize("name, family", [
    ("Soft Roll", "fresh_soft_bun"), ("Bread Slice", "toast"),
    ("Croissant", "flaky_croissant"), ("French Baguette", "baguette"),
    ("Soft Pretzel", "pretzel"), ("Fresh Dough", "raw_dough"),
    ("Sourdough", "other_bread"), ("Focaccia", "other_bread"),
])
def test_bread_family(name, family):
    from paxini_grip.vision_vlm import collection_bread_family
    assert collection_bread_family(name) == family
