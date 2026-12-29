"""ComfyUI-Ixapta: aggregated ComfyUI custom-node entrypoint for the Ixapta video suite.

Aggregates ``NODE_CLASS_MAPPINGS`` and ``NODE_DISPLAY_NAME_MAPPINGS`` across the six
Ixapta acceleration packages without mutating ``sys.path`` or monkeypatching ``importlib``.

- Missing optional component packages (``ModuleNotFoundError`` where
  ``exc.name == spec.package_name``) are recorded in ``MISSING_PACKAGES`` and skipped
  with a single concise ``INFO`` log entry.
- Real import errors inside an installed package (missing sub-dependencies,
  ``ImportError``, ``SyntaxError``, etc.) always propagate.
- Duplicate node keys across any two packages fail closed with ``RuntimeError``.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import importlib
import importlib.util
import logging
from pathlib import Path
from types import ModuleType
from typing import Any

__version__ = "0.1.0"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PackageSpec:
    """Declarative specification for one Ixapta ComfyUI node provider package."""

    dist_name: str
    package_name: str
    nodes_module: str
    checkout_node_file: str


@dataclass(frozen=True)
class AggregationResult:
    """Result returned by :func:`aggregate_nodes`."""

    node_class_mappings: dict[str, type]
    node_display_name_mappings: dict[str, str]
    loaded_packages: tuple[str, ...]
    missing_packages: tuple[str, ...]


PACKAGE_SPECS: tuple[PackageSpec, ...] = (
    PackageSpec(
        dist_name="gguf-gemm",
        package_name="gguf_gemm",
        nodes_module="gguf_gemm.comfyui_nodes",
        checkout_node_file="gguf_dit_gemm_nodes.py",
    ),
    PackageSpec(
        dist_name="causal-vae3d",
        package_name="causal_vae3d",
        nodes_module="causal_vae3d.comfyui_nodes",
        checkout_node_file="causal_vae3d_nodes.py",
    ),
    PackageSpec(
        dist_name="hotswap-lora",
        package_name="hotswap_lora",
        nodes_module="hotswap_lora.comfyui_nodes",
        checkout_node_file="dit_multilora_nodes.py",
    ),
    PackageSpec(
        dist_name="blocksparse-attn3d",
        package_name="blocksparse_attn3d",
        nodes_module="blocksparse_attn3d.comfyui_nodes",
        checkout_node_file="blocksparse_attn3d_nodes.py",
    ),
    PackageSpec(
        dist_name="slabstream",
        package_name="slabstream",
        nodes_module="slabstream.comfyui_nodes",
        checkout_node_file="slabstream_nodes.py",
    ),
    PackageSpec(
        dist_name="fused-lora-bwd",
        package_name="fused_lora_bwd",
        nodes_module="fused_lora_bwd.comfyui_nodes",
        checkout_node_file="fused_lora_bwd_nodes.py",
    ),
)


def _load_checkout_or_bundled_nodes(spec: PackageSpec) -> ModuleType | None:
    """Locate a package's node module from a wheel's ``_comfyui_nodes`` or a ``src/`` checkout.

    This never mutates ``sys.path`` or ``sys.modules``.
    """
    pkg = importlib.import_module(spec.package_name)
    pkg_file = getattr(pkg, "__file__", None)
    if not pkg_file:
        return None
    pkg_dir = Path(pkg_file).resolve().parent
    candidates: list[Path] = [pkg_dir / "_comfyui_nodes" / spec.checkout_node_file]
    if pkg_dir.parent.name == "src":
        candidates.append(pkg_dir.parents[1] / "comfyui_nodes" / spec.checkout_node_file)
    for candidate in candidates:
        if candidate.is_file():
            mod_spec = importlib.util.spec_from_file_location(spec.nodes_module, candidate)
            if mod_spec is None or mod_spec.loader is None:
                raise ImportError(
                    f"Unable to build module spec for {spec.nodes_module!r} from {candidate}"
                )
            module = importlib.util.module_from_spec(mod_spec)
            mod_spec.loader.exec_module(module)
            return module
    return None


def _default_load_nodes(spec: PackageSpec) -> ModuleType:
    """Import ``spec.nodes_module``, falling back to a sibling checkout only when needed."""
    try:
        return importlib.import_module(spec.nodes_module)
    except ModuleNotFoundError as exc:
        if exc.name == spec.package_name:
            raise
        if exc.name == spec.nodes_module:
            loaded = _load_checkout_or_bundled_nodes(spec)
            if loaded is not None:
                return loaded
        raise


def aggregate_nodes(
    specs: Sequence[PackageSpec] = PACKAGE_SPECS,
    loader: Callable[[str], Any] | None = None,
) -> AggregationResult:
    """Load and merge ComfyUI node mappings across ``specs``.

    Parameters
    ----------
    specs:
        Ordered sequence of :class:`PackageSpec` entries to aggregate.
    loader:
        Optional callable ``loader(nodes_module_name) -> module`` used for dependency
        injection in tests. When ``None``, the default importer is used.

    Returns
    -------
    AggregationResult
        Merged class/display mappings along with ``loaded_packages`` and ``missing_packages``.

    Raises
    ------
    RuntimeError
        If any two packages export a duplicate key in ``NODE_CLASS_MAPPINGS`` or
        ``NODE_DISPLAY_NAME_MAPPINGS``.
    """
    node_class_mappings: dict[str, type] = {}
    node_display_name_mappings: dict[str, str] = {}
    class_owners: dict[str, str] = {}
    display_owners: dict[str, str] = {}
    loaded_packages: list[str] = []
    missing_packages: list[str] = []

    for spec in specs:
        try:
            module = (
                _default_load_nodes(spec)
                if loader is None
                else loader(spec.nodes_module)
            )
        except ModuleNotFoundError as exc:
            if exc.name == spec.package_name:
                missing_packages.append(spec.package_name)
                logger.info(
                    "ComfyUI-Ixapta: optional package %s (%s) is not installed; skipping its nodes.",
                    spec.package_name,
                    spec.dist_name,
                )
                continue
            raise

        class_map = getattr(module, "NODE_CLASS_MAPPINGS", None)
        if not isinstance(class_map, Mapping):
            raise RuntimeError(
                f"Module {spec.nodes_module!r} does not export a valid NODE_CLASS_MAPPINGS mapping."
            )

        display_map = getattr(module, "NODE_DISPLAY_NAME_MAPPINGS", {})
        if not isinstance(display_map, Mapping):
            raise RuntimeError(
                f"Module {spec.nodes_module!r} does not export a valid NODE_DISPLAY_NAME_MAPPINGS mapping."
            )

        for node_key, node_cls in class_map.items():
            if node_key in node_class_mappings:
                raise RuntimeError(
                    f"Duplicate ComfyUI node key {node_key!r} exported by both "
                    f"{class_owners[node_key]!r} and {spec.package_name!r}."
                )
            class_owners[node_key] = spec.package_name
            node_class_mappings[node_key] = node_cls

        for node_key, display_name in display_map.items():
            if node_key in node_display_name_mappings:
                raise RuntimeError(
                    f"Duplicate ComfyUI display name key {node_key!r} exported by both "
                    f"{display_owners[node_key]!r} and {spec.package_name!r}."
                )
            display_owners[node_key] = spec.package_name
            node_display_name_mappings[node_key] = display_name

        loaded_packages.append(spec.package_name)

    return AggregationResult(
        node_class_mappings=node_class_mappings,
        node_display_name_mappings=node_display_name_mappings,
        loaded_packages=tuple(loaded_packages),
        missing_packages=tuple(missing_packages),
    )


_RESULT = aggregate_nodes()

NODE_CLASS_MAPPINGS: dict[str, type] = _RESULT.node_class_mappings
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = _RESULT.node_display_name_mappings
LOADED_PACKAGES: tuple[str, ...] = _RESULT.loaded_packages
MISSING_PACKAGES: tuple[str, ...] = _RESULT.missing_packages

__all__ = [
    "AggregationResult",
    "LOADED_PACKAGES",
    "MISSING_PACKAGES",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "PACKAGE_SPECS",
    "PackageSpec",
    "__version__",
    "aggregate_nodes",
]
