"""Cross-language parity: replay the TypeScript-generated golden traces.

The golden file is produced by parity/pipelineGolden.test.ts from the browser's
GestureRecognitionPipeline (`UPDATE_GOLDEN=1 npx vitest run parity`). Every
frame of every scenario must give the same categorical output and the same
numbers (within 1e-7) in the Python port.
"""

import json
import math
from pathlib import Path

import pytest

from silentsos_service.core.recognition_pipeline import GestureRecognitionPipeline

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "pipeline_golden.json").read_text())
FIELDS = GOLDEN["fields"]
SHAPES = GOLDEN["shapes"]


def to_result(frame):
    hand = frame["hand"]
    if hand is None:
        return {"gestures": [], "landmarks": [], "handedness": []}
    points = SHAPES[hand["shape"]]
    result = {
        "gestures": [[{"categoryName": hand["gesture"], "score": hand["score"]}]],
        "landmarks": [[{"x": p["x"] + hand["dx"], "y": p["y"] + hand["dy"], "z": p["z"]} for p in points]],
        "handedness": [[{"categoryName": hand["handedness"]}]],
    }
    if hand["world"]:
        result["worldLandmarks"] = [[{"x": p["x"], "y": p["y"], "z": p["z"]} for p in points]]
    return result


def actual_row(processed):
    wire = processed.to_wire()
    g = wire["geometry"]
    f = g["fingers"]
    values = dict(wire)
    values.update(
        {
            "geometry.pose": g["pose"],
            "geometry.confidence": g["confidence"],
            "geometry.fingers": ",".join([f["thumb"], f["index"], f["middle"], f["ring"], f["pinky"]]),
            "geometry.available": g["available"],
            "geometry.thumbToPalmCenter": g["thumbToPalmCenter"],
            "geometry.palmScale": g["palmScale"],
            "geometry.geometryQuality": g["geometryQuality"],
            "geometry.source": g["source"],
        }
    )
    return [values[name] for name in FIELDS]


def same(expected, actual):
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(expected, actual, rel_tol=0, abs_tol=1e-7)
    return expected == actual


def test_golden_file_has_meaningful_coverage():
    rows = [row for scenario in GOLDEN["scenarios"] for row in scenario["expected"]]
    assert len(rows) >= 3_000
    assert sum(row[FIELDS.index("confirmedNow")] is True for row in rows) > 5
    assert sum(row[FIELDS.index("criticalConfirmedNow")] is True for row in rows) > 5


@pytest.mark.parametrize("index", range(len(GOLDEN["scenarios"])))
def test_python_pipeline_matches_typescript_frame_by_frame(index):
    scenario = GOLDEN["scenarios"][index]
    pipeline = GestureRecognitionPipeline()
    for frame_number, (frame, expected) in enumerate(zip(scenario["frames"], scenario["expected"])):
        actual = actual_row(pipeline.process_result(to_result(frame), frame["t"], frame["aspect"]))
        mismatches = [
            f"{name}: ts={e!r} py={a!r}" for name, e, a in zip(FIELDS, expected, actual) if not same(e, a)
        ]
        assert not mismatches, f"scenario {index} frame {frame_number} t={frame['t']}: " + "; ".join(mismatches)
