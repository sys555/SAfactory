from pathlib import Path
from argparse import Namespace
import json

import pytest
import torch
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter, load_state_dict, save_state_dict

from rl.stage_patcheval_critic import stage
from rl.convert_patcheval_critic_qg8 import check_reusable_conversion


def test_staging_preserves_model_chunks_and_drops_optimizer(tmp_path: Path):
    source, output = tmp_path / "source", tmp_path / "stage"
    source.mkdir()
    original = {
        "embedding.word_embeddings.weight": torch.arange(24).reshape(6, 4),
        "decoder.layers.0.self_attention.in_proj.weight.query": torch.randn(2, 4),
        "output_layer.weight": torch.randn(1, 4),
        "optimizer.state.weight": torch.randn(40),
    }
    save_state_dict(original, FileSystemWriter(str(source)), no_dist=True)
    stage(source, output)
    reader = FileSystemReader(str(output / "iter_0000000"))
    expected = {key: value for key, value in original.items() if not key.startswith("optimizer.")}
    assert set(reader.read_metadata().state_dict_metadata) == set(expected)
    actual = {key: torch.empty_like(value) for key, value in expected.items()}
    load_state_dict(actual, storage_reader=reader, no_dist=True)
    for key in expected:
        assert torch.equal(actual[key], expected[key])
    with pytest.raises(FileExistsError):
        stage(source, output)
    assert (source / ".metadata").is_file()


def test_reuse_requires_same_source_and_native_validation(tmp_path):
    source, reference, output = (tmp_path / name for name in ("source", "reference", "output"))
    for directory in (source, reference, output):
        directory.mkdir()
        (directory / ".metadata").touch()
    args = Namespace(model_role="critic", source_query_groups=4, target_query_groups=4,
                     num_attention_heads=24, head_dim=256, reference=reference)
    manifest = dict(format_version=2, model_role="critic", source_query_groups=4,
                    target_query_groups=4, num_attention_heads=24, head_dim=256,
                    source=str(source), reference=str(reference),
                    validation=dict(backend="megatron-native", all_tensors_equal=True,
                                    extra_state_count=193))
    report = output / "model_conversion.json"
    report.write_text(json.dumps(manifest))
    assert check_reusable_conversion(args, source, output) == manifest
    manifest["source"] = str(tmp_path / "other-source")
    report.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="source checkpoint differs"):
        check_reusable_conversion(args, source, output)
    manifest["source"] = str(source)
    manifest["validation"]["all_tensors_equal"] = False
    report.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="native tensor equality"):
        check_reusable_conversion(args, source, output)


def test_reuse_recognizes_staged_source_provenance(tmp_path):
    source, reference, output = (tmp_path / name for name in ("source", "reference", "output"))
    source.mkdir()
    original = tmp_path / "original" / "iter_0000025"
    original.mkdir(parents=True)
    expected = {"embedding.word_embeddings.weight": torch.ones(2, 4)}
    save_state_dict(expected, FileSystemWriter(str(original)), no_dist=True)
    stage(original, source / "stage")
    reference.mkdir()
    (reference / ".metadata").touch()
    output.mkdir()
    manifest = dict(format_version=2, model_role="critic", source_query_groups=4,
                    target_query_groups=4, num_attention_heads=24, head_dim=256,
                    source=str(source / "stage" / "iter_0000000"), reference=str(reference),
                    validation=dict(backend="megatron-native", all_tensors_equal=True,
                                    extra_state_count=193))
    (output / "model_conversion.json").write_text(json.dumps(manifest))
    args = Namespace(model_role="critic", source_query_groups=4, target_query_groups=4,
                     num_attention_heads=24, head_dim=256, reference=reference)
    assert check_reusable_conversion(args, original, output) == manifest
