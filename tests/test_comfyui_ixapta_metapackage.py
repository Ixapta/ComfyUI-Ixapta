"""Verification suite for the ComfyUI-Ixapta meta-package entrypoint."""

import importlib.util
import logging
from pathlib import Path
import sys
import tomllib
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
INIT_FILE = REPO_ROOT / "__init__.py"

EXPECTED_PACKAGES = (
    "gguf_gemm",
    "causal_vae3d",
    "hotswap_lora",
    "blocksparse_attn3d",
    "slabstream",
    "fused_lora_bwd",
)

EXPECTED_NODES: dict[str, tuple[str, str]] = {
    "IxiGGUFOutlierSafeConfig": ("Ixapta GGUF Outlier-Safe Config", "Ixapta/GGUF"),
    "IxiGGUFDiTGEMMPatcher": ("Ixapta GGUF DiT GEMM Patcher", "Ixapta/GGUF"),
    "IxiVAEDecodeWavefront": ("Wavefront VAE Decode", "Ixapta/VAE3D"),
    "IxiVAEDecodeWavefrontConfig": ("Wavefront Decode Config", "Ixapta/VAE3D"),
    "IxiMultiLoRAStackPatcher": ("Multi-LoRA Stack", "Ixapta/MultiLoRA"),
    "IxiRegionalLoRAMaskCouple": ("Regional LoRA Mask Couple", "Ixapta/MultiLoRA"),
    "IxiHotSwapLoRAPool": ("Hot-Swap LoRA Pool", "Ixapta/MultiLoRA"),
    "IxiBlockSparse3DMaskConfig": ("Ixapta 3D Block-Sparse Mask Config", "Ixapta/Attention"),
    "IxiBlockSparse3DAttentionPatcher": (
        "Ixapta 3D Block-Sparse Attention Patcher",
        "Ixapta/Attention",
    ),
    "SlabStreamModelPatcher": ("SlabStream Model Patcher", "Ixapta/SlabStream"),
    "SlabStreamVRAMConfig": ("SlabStream VRAM Config", "Ixapta/SlabStream"),
    "IxiLoRABwdModelPatcher": ("Ixapta LoRA ModelPatcher", "Ixapta/LoRA Training"),
    "IxiLoRABwdTrainStep": ("Ixapta LoRA TrainStep", "Ixapta/LoRA Training"),
    "IxiLoRABwdExportSafetensors": ("Ixapta LoRA ExportSafetensors", "Ixapta/LoRA Training"),
}


def _load_entrypoint():
    """Load the repo root ``__init__.py`` directly without mutating ``sys.path`` or ``sys.modules``."""
    spec = importlib.util.spec_from_file_location("comfyui_ixapta_entrypoint", INIT_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_full_six_package_aggregation_and_node_contracts():
    sys_path_before = list(sys.path)
    meta = _load_entrypoint()
    assert sys.path == sys_path_before

    for export in (
        "LOADED_PACKAGES",
        "MISSING_PACKAGES",
        "PACKAGE_SPECS",
        "NODE_CLASS_MAPPINGS",
        "NODE_DISPLAY_NAME_MAPPINGS",
        "aggregate_nodes",
    ):
        assert export in meta.__all__
        assert hasattr(meta, export)

    assert len(meta.PACKAGE_SPECS) == 6
    assert meta.LOADED_PACKAGES == EXPECTED_PACKAGES
    assert meta.MISSING_PACKAGES == ()

    class_map = meta.NODE_CLASS_MAPPINGS
    display_map = meta.NODE_DISPLAY_NAME_MAPPINGS
    assert len(class_map) == 14
    assert len(display_map) == 14
    assert set(class_map) == set(EXPECTED_NODES)
    assert set(display_map) == set(EXPECTED_NODES)

    for node_name, (expected_display, expected_category) in EXPECTED_NODES.items():
        node_cls = class_map[node_name]
        assert display_map[node_name] == expected_display

        assert callable(getattr(node_cls, "INPUT_TYPES", None)), f"{node_name} missing INPUT_TYPES"
        input_types = node_cls.INPUT_TYPES()
        assert isinstance(input_types, dict) and isinstance(input_types.get("required"), dict)

        return_types = getattr(node_cls, "RETURN_TYPES", None)
        assert isinstance(return_types, tuple) and len(return_types) >= 1
        assert all(isinstance(rt, str) and rt for rt in return_types)

        func_name = getattr(node_cls, "FUNCTION", None)
        assert isinstance(func_name, str) and func_name
        assert callable(getattr(node_cls, func_name, None)), f"{node_name}.{func_name} not callable"

        category = getattr(node_cls, "CATEGORY", None)
        assert isinstance(category, str) and category.startswith("Ixapta/")
        assert category == expected_category

    assert class_map["IxiGGUFOutlierSafeConfig"].RETURN_TYPES == ("IXAPTA_GGUF_CONFIG",)
    assert (
        class_map["IxiGGUFDiTGEMMPatcher"].INPUT_TYPES()["optional"]["config"][0]
        == "IXAPTA_GGUF_CONFIG"
    )
    assert class_map["IxiVAEDecodeWavefrontConfig"].RETURN_TYPES == ("IXAPTA_VAE3D_CONFIG",)
    assert (
        class_map["IxiVAEDecodeWavefront"].INPUT_TYPES()["optional"]["wavefront_config"][0]
        == "IXAPTA_VAE3D_CONFIG"
    )
    assert class_map["IxiLoRABwdModelPatcher"].RETURN_TYPES == ("MODEL", "IXAPTA_LORA_PATCH")
    assert (
        class_map["IxiLoRABwdTrainStep"].INPUT_TYPES()["required"]["patch"][0]
        == "IXAPTA_LORA_PATCH"
    )
    assert class_map["IxiLoRABwdTrainStep"].RETURN_TYPES == ("IXAPTA_LORA_PATCH", "FLOAT")
    assert (
        class_map["IxiLoRABwdExportSafetensors"].INPUT_TYPES()["required"]["patch"][0]
        == "IXAPTA_LORA_PATCH"
    )


def test_partial_install_skips_missing_packages_cleanly(caplog):
    meta = _load_entrypoint()

    class _DummyGGUF:
        pass

    class _DummySlab:
        pass

    available = {
        "gguf_gemm.comfyui_nodes": SimpleNamespace(
            NODE_CLASS_MAPPINGS={"DummyGGUF": _DummyGGUF},
            NODE_DISPLAY_NAME_MAPPINGS={"DummyGGUF": "Dummy GGUF"},
        ),
        "slabstream.comfyui_nodes": SimpleNamespace(
            NODE_CLASS_MAPPINGS={"DummySlab": _DummySlab},
            NODE_DISPLAY_NAME_MAPPINGS={"DummySlab": "Dummy Slab"},
        ),
    }

    def fake_loader(nodes_module: str):
        if nodes_module in available:
            return available[nodes_module]
        pkg_name = nodes_module.split(".", 1)[0]
        raise ModuleNotFoundError(f"No module named {pkg_name!r}", name=pkg_name)

    with caplog.at_level(logging.INFO, logger=meta.logger.name):
        result = meta.aggregate_nodes(loader=fake_loader)

    assert result.loaded_packages == ("gguf_gemm", "slabstream")
    assert result.missing_packages == (
        "causal_vae3d",
        "hotswap_lora",
        "blocksparse_attn3d",
        "fused_lora_bwd",
    )
    assert result.node_class_mappings == {"DummyGGUF": _DummyGGUF, "DummySlab": _DummySlab}
    assert result.node_display_name_mappings == {
        "DummyGGUF": "Dummy GGUF",
        "DummySlab": "Dummy Slab",
    }
    assert len(caplog.records) == 4
    for missing_pkg in result.missing_packages:
        assert any(missing_pkg in rec.getMessage() for rec in caplog.records)


def test_partial_install_all_missing():
    meta = _load_entrypoint()

    def all_missing_loader(nodes_module: str):
        pkg_name = nodes_module.split(".", 1)[0]
        raise ModuleNotFoundError(f"No module named {pkg_name!r}", name=pkg_name)

    result = meta.aggregate_nodes(loader=all_missing_loader)
    assert result.loaded_packages == ()
    assert result.missing_packages == EXPECTED_PACKAGES
    assert result.node_class_mappings == {}
    assert result.node_display_name_mappings == {}


def test_duplicate_node_class_key_fails_closed():
    meta = _load_entrypoint()

    class _NodeA:
        pass

    class _NodeB:
        pass

    modules = {
        "gguf_gemm.comfyui_nodes": SimpleNamespace(
            NODE_CLASS_MAPPINGS={"SharedNode": _NodeA},
            NODE_DISPLAY_NAME_MAPPINGS={"SharedNode": "Node A"},
        ),
        "causal_vae3d.comfyui_nodes": SimpleNamespace(
            NODE_CLASS_MAPPINGS={"SharedNode": _NodeB},
            NODE_DISPLAY_NAME_MAPPINGS={"SharedNode": "Node B"},
        ),
    }

    def colliding_loader(nodes_module: str):
        if nodes_module in modules:
            return modules[nodes_module]
        pkg_name = nodes_module.split(".", 1)[0]
        raise ModuleNotFoundError(f"No module named {pkg_name!r}", name=pkg_name)

    with pytest.raises(RuntimeError, match="Duplicate ComfyUI node key 'SharedNode'"):
        meta.aggregate_nodes(loader=colliding_loader)


def test_duplicate_display_name_key_fails_closed():
    meta = _load_entrypoint()

    class _NodeA:
        pass

    class _NodeB:
        pass

    modules = {
        "gguf_gemm.comfyui_nodes": SimpleNamespace(
            NODE_CLASS_MAPPINGS={"NodeA": _NodeA},
            NODE_DISPLAY_NAME_MAPPINGS={"SharedDisplay": "Display A"},
        ),
        "causal_vae3d.comfyui_nodes": SimpleNamespace(
            NODE_CLASS_MAPPINGS={"NodeB": _NodeB},
            NODE_DISPLAY_NAME_MAPPINGS={"SharedDisplay": "Display B"},
        ),
    }

    def colliding_loader(nodes_module: str):
        if nodes_module in modules:
            return modules[nodes_module]
        pkg_name = nodes_module.split(".", 1)[0]
        raise ModuleNotFoundError(f"No module named {pkg_name!r}", name=pkg_name)

    with pytest.raises(RuntimeError, match="Duplicate ComfyUI display name key 'SharedDisplay'"):
        meta.aggregate_nodes(loader=colliding_loader)


def test_internal_import_errors_propagate_and_are_not_swallowed():
    meta = _load_entrypoint()

    def broken_subdep_loader(nodes_module: str):
        if nodes_module == "gguf_gemm.comfyui_nodes":
            raise ModuleNotFoundError("No module named 'some_missing_subdep'", name="some_missing_subdep")
        pkg_name = nodes_module.split(".", 1)[0]
        raise ModuleNotFoundError(f"No module named {pkg_name!r}", name=pkg_name)

    with pytest.raises(ModuleNotFoundError, match="some_missing_subdep"):
        meta.aggregate_nodes(loader=broken_subdep_loader)

    def broken_symbol_loader(nodes_module: str):
        if nodes_module == "slabstream.comfyui_nodes":
            raise ImportError("cannot import name 'missing_symbol' from 'slabstream'")
        pkg_name = nodes_module.split(".", 1)[0]
        raise ModuleNotFoundError(f"No module named {pkg_name!r}", name=pkg_name)

    with pytest.raises(ImportError, match="missing_symbol"):
        meta.aggregate_nodes(loader=broken_symbol_loader)

    def broken_submodule_loader(nodes_module: str):
        if nodes_module == "causal_vae3d.comfyui_nodes":
            raise ModuleNotFoundError(
                "No module named 'causal_vae3d.comfyui_nodes'",
                name="causal_vae3d.comfyui_nodes",
            )
        pkg_name = nodes_module.split(".", 1)[0]
        raise ModuleNotFoundError(f"No module named {pkg_name!r}", name=pkg_name)

    with pytest.raises(ModuleNotFoundError, match="causal_vae3d.comfyui_nodes"):
        meta.aggregate_nodes(loader=broken_submodule_loader)

    def syntax_error_loader(nodes_module: str):
        if nodes_module == "fused_lora_bwd.comfyui_nodes":
            raise SyntaxError("broken syntax in node file")
        pkg_name = nodes_module.split(".", 1)[0]
        raise ModuleNotFoundError(f"No module named {pkg_name!r}", name=pkg_name)

    with pytest.raises(SyntaxError, match="broken syntax"):
        meta.aggregate_nodes(loader=syntax_error_loader)


def test_pyproject_comfy_metadata_and_logo_assets():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "comfyui-ixapta"
    assert data["project"]["version"] == "0.1.0"
    assert data["project"]["license"] == "MIT"

    comfy = data["tool"]["comfy"]
    assert comfy["PublisherId"] == "ixapta"
    assert comfy["DisplayName"] == "ComfyUI-Ixapta"
    assert (
        comfy["Icon"]
        == "https://raw.githubusercontent.com/Ixapta/ComfyUI-Ixapta/main/assets/ixapta-logo-dark.svg"
    )

    assert (REPO_ROOT / "assets" / "ixapta-logo-dark.svg").is_file()
    assert (REPO_ROOT / "assets" / "ixapta-logo-light.svg").is_file()
    assert len(data["project"]["optional-dependencies"]["all"]) == 6
