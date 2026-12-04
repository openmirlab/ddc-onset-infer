"""Independent native export gate and a deliberately corrupted graph refusal.

These optional tool tests exercise actual ONNX Runtime, never a patched reference.
Reads: tools/export_onnx.py and generated percussion/silence, no recorded media.
"""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("ddc_export_tool", ROOT / "tools/export_onnx.py")
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def test_independent_native_export_passes(tmp_path):
    receipt = tool.export(tmp_path / "artifacts")
    assert all(row["passed"] for row in receipt["fixtures"])
    assert receipt["fixtures"][0]["onset_frames"], "generated music must exercise nonempty onset output"
    assert receipt["fixtures"][-1]["onset_frames"] == []
    assert set(p.name for p in (tmp_path / "artifacts").iterdir()) == tool.OUTPUT_FILES


def test_actual_wrong_graph_refuses_and_preserves_destination(tmp_path, monkeypatch):
    import onnx
    from onnx import helper

    original = tool._write_graph

    def corrupt(path):
        original(path)
        graph = onnx.load(path)
        for node in graph.graph.node:
            for index, name in enumerate(node.output):
                if name == "salience":
                    node.output[index] = "salience_original"
        graph.graph.node.extend([
            helper.make_node("Constant", [], ["wrong_offset"], value=helper.make_tensor("offset", onnx.TensorProto.FLOAT, [], [.1])),
            helper.make_node("Add", ["salience_original", "wrong_offset"], ["salience"]),
        ])
        onnx.save(graph, path)

    monkeypatch.setattr(tool, "_write_graph", corrupt)
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "ddc.onnx"
    sentinel.write_bytes(b"previous verified output")
    with pytest.raises(ValueError, match="unpatched reference comparison failed"):
        tool.export(output)
    assert sentinel.read_bytes() == b"previous verified output"
    assert sorted(p.name for p in output.iterdir()) == ["ddc.onnx"]
    assert not list(tmp_path.glob(".ddc-export-*"))
