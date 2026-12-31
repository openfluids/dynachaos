"""Config-driven analysis workflow for scalar/reduced time signals."""

from __future__ import annotations

import json
import math
import sys
import time
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile

import numpy as np

from dynachaos.config import load_jsonc
from dynachaos.diagnostics import permutation, recurrence
from dynachaos.diagnostics._validation import real_float64
from dynachaos.diagnostics.correlation import correlation_dimension
from dynachaos.diagnostics.recurrence import (
    embed_time_delay,
    recurrence_matrix,
    rqa,
    rqa_from_trajectory,
)
from dynachaos.diagnostics.reliability import ReliabilityRecord, _json_safe
from dynachaos.io.paths import replace_outputs
from dynachaos.maps import logistic
from dynachaos.utils.system import get_rss_mb

DENSE_RQA_DEFAULT_MAX_BYTES = 4 * 1024**3
DENSE_RQA_SCALE_EVIDENCE = "benchmarks/results/scale_envelope.md"


class WorkflowError(RuntimeError):
    """User-facing workflow error with no traceback required."""


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise WorkflowError(f"{name} must be an object")
    return value


def _finite_number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _check_fields(obj: dict[str, Any], path: str, allowed: set[str]) -> None:
    for key, value in obj.items():
        field = f"{path}.{key}"
        if key not in allowed:
            raise WorkflowError(f"unknown option {field}")
        if key in {"normalise", "return_stderr", "allow_dense_rqa_beyond_envelope"}:
            if not isinstance(value, bool):
                raise WorkflowError(f"{field} must be the JSON boolean true or false")
        elif key in {"d", "tau", "l_min", "v_min", "n_r", "max_pairs", "n", "dense_rqa_max_bytes"}:
            if type(value) is not int or value < 1:
                raise WorkflowError(f"{field} must be a positive integer")
            if key in {"d", "tau", "l_min", "v_min", "n_r", "n"} and value > sys.maxsize:
                raise WorkflowError(f"{field} exceeds the platform index limit")
        elif key in {"seed", "theiler_window"}:
            if type(value) is not int or value < 0:
                raise WorkflowError(f"{field} must be a non-negative integer")
        elif key in {"a", "x0", "eps", "percentile"}:
            if key == "eps" and value is None:
                continue
            if not _finite_number(value):
                raise WorkflowError(f"{field} must be a finite number")
        elif key == "npz_key" and value is None:
            continue
        elif key in {"npz_key", "path", "dir", "output_dir", "metric", "norm", "name"}:
            if not isinstance(value, str) or not value:
                raise WorkflowError(f"{field} must be a nonempty string")


_RQA_KEYS = {"embedding", "eps", "percentile", "metric", "l_min", "v_min"}
_DIAGNOSTICS = {
    "permutation_entropy": {"d", "tau", "normalise"},
    "correlation_dimension": {
        "embedding",
        "n_r",
        "r_range",
        "max_pairs",
        "theiler_window",
        "norm",
        "return_stderr",
    },
    "rqa_dense": _RQA_KEYS,
    "rqa_streaming": _RQA_KEYS,
}


def _validate_diagnostics(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list) or not items:
        raise WorkflowError("diagnostics must be a non-empty list")
    seen = set()
    for index, item in enumerate(items):
        path = f"diagnostics[{index}]"
        diag = _require_mapping(item, path)
        name = diag.get("name")
        if not name:
            raise WorkflowError("diagnostic entry is missing name")
        if not isinstance(name, str) or name not in _DIAGNOSTICS:
            raise WorkflowError(f"unsupported diagnostic name '{name}'")
        if name in seen:
            raise WorkflowError(f"duplicate diagnostic name '{name}'")
        seen.add(name)
        _check_fields(diag, path, _DIAGNOSTICS[name] | {"name"})
        if "embedding" in diag:
            emb_path = f"{path}.embedding"
            _check_fields(_require_mapping(diag["embedding"], emb_path), emb_path, {"d", "tau"})
        if name == "permutation_entropy" and not 2 <= diag.get("d", 5) <= 10:
            raise WorkflowError(f"{path}.d must be between 2 and 10")
        if diag.get("norm", "chebyshev") not in {"chebyshev", "euclidean"}:
            raise WorkflowError(f"{path}.norm must be chebyshev or euclidean")
        if name == "rqa_streaming":
            try:
                recurrence._validate_streaming_metric(diag.get("metric", "euclidean"))
            except ValueError as exc:
                raise WorkflowError(f"{path}.metric: {exc}") from exc
        if diag.get("eps") is not None and diag["eps"] < 0:
            raise WorkflowError(f"{path}.eps must be non-negative")
        if not 0 <= diag.get("percentile", 5) <= 100:
            raise WorkflowError(f"{path}.percentile must be between 0 and 100")
        bounds = diag.get("r_range")
        if bounds is not None and (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not all(map(_finite_number, bounds))
            or not 0 < bounds[0] < bounds[1]
        ):
            raise WorkflowError(f"{path}.r_range must be a positive ascending pair")
    return items


def _load_signal_from_file(path: Path, *, npz_key: str | None) -> np.ndarray:
    if not path.exists():
        raise WorkflowError(f"input file does not exist: {path}")
    try:
        data = np.load(path)
        if isinstance(data, np.lib.npyio.NpzFile):
            with data:
                keys = list(data.files)
                if npz_key is None:
                    if len(keys) != 1:
                        raise WorkflowError(
                            f"npz input has multiple arrays {keys}; set input.npz_key in the config"
                        )
                    npz_key = keys[0]
                if npz_key not in data:
                    raise WorkflowError(f"npz input does not contain array '{npz_key}'")
                data = data[npz_key]
        elif npz_key is not None:
            raise WorkflowError("input.npz_key requires an NPZ file")
    except (OSError, EOFError, BadZipFile, zlib.error) as exc:
        raise WorkflowError(f"could not read input file {path}: {exc}") from exc
    try:
        return real_float64(data)
    except ValueError as exc:
        raise WorkflowError(f"input signal: {exc}") from exc


def _generated_signal(cfg: dict[str, Any]) -> np.ndarray:
    name = str(cfg.get("name", ""))
    if name != "logistic":
        raise WorkflowError(f"unsupported generated benchmark signal '{name}'")
    n = int(cfg.get("n", 0))
    if n < 1:
        raise WorkflowError("generated.n must be a positive integer")
    a = float(cfg.get("a", 1.99))
    x = np.empty(n, dtype=np.float64)
    if "x0" in cfg:
        x[0] = float(cfg["x0"])
    else:
        seed = int(cfg.get("seed", 0))
        x[0] = float(np.random.default_rng(seed).uniform(0.05, 0.95))
    for i in range(1, n):
        x[i] = logistic(x[i - 1], a)
    return x


def _load_signal(cfg: dict[str, Any], config_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    input_cfg = _require_mapping(cfg.get("input", {}), "input")
    _check_fields(input_cfg, "input", {"generated", "path", "npz_key"})
    if "generated" in input_cfg and "path" in input_cfg:
        raise WorkflowError("input must set either path or generated, not both")
    if "generated" in input_cfg:
        if "npz_key" in input_cfg:
            raise WorkflowError("input.npz_key requires an NPZ file")
        generated = _require_mapping(input_cfg["generated"], "input.generated")
        _check_fields(generated, "input.generated", {"name", "n", "x0", "seed", "a"})
        signal = _generated_signal(generated)
        source = {"kind": "generated", **generated}
    elif "path" in input_cfg:
        path = Path(str(input_cfg["path"]))
        if not path.is_absolute():
            path = (config_path.parent / path).resolve()
        signal = _load_signal_from_file(path, npz_key=input_cfg.get("npz_key"))
        source = {"kind": "file", "path": str(path), "npz_key": input_cfg.get("npz_key")}
    else:
        raise WorkflowError("input must set either path or generated")

    if signal.ndim != 1:
        raise WorkflowError(f"input signal must be 1D; got shape {tuple(signal.shape)}")
    if signal.size == 0:
        raise WorkflowError("input signal must be non-empty")
    if not np.all(np.isfinite(signal)):
        raise WorkflowError("input signal must contain only finite values")
    return signal.astype(np.float64, copy=False), source


def _embedded(signal: np.ndarray, diag_cfg: dict[str, Any]) -> tuple[np.ndarray, dict[str, int]]:
    emb_cfg = _require_mapping(diag_cfg.get("embedding", {}), "diagnostic.embedding")
    d = int(emb_cfg.get("d", 1))
    tau = int(emb_cfg.get("tau", 1))
    if d == 1:
        return signal[:, np.newaxis], {"d": d, "tau": tau}
    return embed_time_delay(signal, d=d, tau=tau), {"d": d, "tau": tau}


def _dense_rqa_limit(cfg: dict[str, Any]) -> tuple[int, bool]:
    limits = _require_mapping(cfg.get("scale_limits", {}), "scale_limits")
    max_bytes = int(limits.get("dense_rqa_max_bytes", DENSE_RQA_DEFAULT_MAX_BYTES))
    allow = limits.get("allow_dense_rqa_beyond_envelope", False)
    return max_bytes, allow


def _run_diagnostic(
    signal: np.ndarray, diag_cfg: dict[str, Any], workflow_cfg: dict[str, Any]
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    name = str(diag_cfg.get("name", ""))
    if not name:
        raise WorkflowError("diagnostic entry is missing name")

    t0 = time.perf_counter()
    if name == "permutation_entropy":
        d = int(diag_cfg.get("d", 5))
        tau = int(diag_cfg.get("tau", 1))
        normalise = bool(diag_cfg.get("normalise", True))
        value = permutation.permutation_entropy(signal, d=d, tau=tau, normalise=normalise)
        record = ReliabilityRecord(
            method_name=name,
            backend="rust" if permutation._RUST_AVAILABLE else "python",
            parameters={"d": d, "tau": tau, "normalise": normalise},
            data_length=int(signal.size),
            data_shape=tuple(int(v) for v in signal.shape),
            sampling_downsampling_note="no sampling/downsampling; scalar signal used directly",
        )
        result = {"value": value}
    elif name == "correlation_dimension":
        traj, embedding = _embedded(signal, diag_cfg)
        return_stderr = bool(diag_cfg.get("return_stderr", True))
        output = correlation_dimension(
            traj,
            n_r=int(diag_cfg.get("n_r", 50)),
            r_range=tuple(map(float, diag_cfg["r_range"])) if diag_cfg.get("r_range") else None,
            max_pairs=int(diag_cfg.get("max_pairs", 500_000)),
            theiler_window=int(diag_cfg.get("theiler_window", 0)),
            norm=str(diag_cfg.get("norm", "chebyshev")),
            return_stderr=return_stderr,
            return_metadata=True,
        )
        if return_stderr:
            d2, radii, corr, stderr, slopes, mask, record = output
            result = {"D2": d2, "D2_stderr": stderr}
        else:
            d2, radii, corr, slopes, mask, record = output
            result = {"D2": d2}
        result.update(
            {
                "r_values": radii,
                "C_values": corr,
                "local_slopes": slopes,
                "scaling_mask": mask,
                "embedding": embedding,
            }
        )
    elif name in {"rqa_streaming", "rqa_dense"}:
        traj, embedding = _embedded(signal, diag_cfg)
        eps = diag_cfg.get("eps")
        eps = None if eps is None else float(eps)
        metric = str(diag_cfg.get("metric", "euclidean"))
        percentile = float(diag_cfg.get("percentile", 5))
        l_min = int(diag_cfg.get("l_min", 2))
        v_min = int(diag_cfg.get("v_min", 2))
        if name == "rqa_dense":
            predicted_bytes = int(8 * traj.shape[0] * traj.shape[0])
            max_bytes, allow = _dense_rqa_limit(workflow_cfg)
            if predicted_bytes > max_bytes and not allow:
                raise WorkflowError(
                    "dense RQA request exceeds the configured scale envelope: "
                    f"8*N^2={predicted_bytes} bytes > {max_bytes} bytes for N={traj.shape[0]}; "
                    "use rqa_streaming_from_trajectory/rqa_streaming or set "
                    "scale_limits.allow_dense_rqa_beyond_envelope=true explicitly in the config"
                )
            matrix, eps_used = recurrence_matrix(
                traj, eps=eps, metric=metric, percentile=percentile
            )
            stats = rqa(matrix, l_min=l_min, v_min=v_min)
            record = ReliabilityRecord(
                method_name="rqa_dense",
                backend="rust" if recurrence._RUST_AVAILABLE else "python",
                parameters={
                    "eps": eps_used,
                    "metric": metric,
                    "percentile": percentile,
                    "l_min": l_min,
                    "v_min": v_min,
                },
                data_length=int(traj.shape[0]),
                data_shape=tuple(int(v) for v in traj.shape),
                sampling_downsampling_note=(
                    "no sampling/downsampling; dense recurrence matrix materialized"
                ),
                validity_warnings=[],
                unresolved_verdicts=[],
                scale_evidence={
                    "artifact_path": DENSE_RQA_SCALE_EVIDENCE,
                    "dense_bytes_formula": "8*N^2",
                    "predicted_dense_bytes": predicted_bytes,
                },
            )
        else:
            stats, record = rqa_from_trajectory(
                traj,
                eps=eps,
                metric=metric,
                percentile=percentile,
                l_min=l_min,
                v_min=v_min,
                return_metadata=True,
            )
        result = {"stats": stats, "embedding": embedding}
    else:
        raise WorkflowError(f"unsupported diagnostic name '{name}'")

    elapsed = time.perf_counter() - t0
    cost = {"wall_time_seconds": elapsed, "peak_rss_mb": get_rss_mb()}
    return name, _json_safe(result), {"cost": _json_safe(cost), "reliability": record.to_dict()}


def _write_summary(
    path: Path,
    *,
    config_path: Path,
    source: dict[str, Any],
    signal: np.ndarray,
    diagnostics: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    lines = [
        "# dynachaos analysis workflow summary",
        "",
        f"- Config: `{config_path}`",
        f"- Input source: `{source}`",
        f"- Signal length N: {signal.size}",
        "- Results JSON: `results.json`",
        "- Metadata JSON: `metadata.json`",
        "",
        "## Diagnostics",
    ]
    for name, result in diagnostics.items():
        lines.append(f"- `{name}`: {json.dumps(_json_safe(result), sort_keys=True)[:500]}")
    lines.extend(
        [
            "",
            "## Scale/cost metadata",
            "",
            "```json",
            json.dumps(metadata["scale_cost"], indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_workflow(config_path: str | Path) -> dict[str, Path]:
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise WorkflowError(f"config file does not exist: {config_path}")
    cfg = _require_mapping(load_jsonc(config_path), "config")
    _check_fields(cfg, "config", {"input", "output", "output_dir", "scale_limits", "diagnostics"})
    _check_fields(
        _require_mapping(cfg.get("scale_limits", {}), "scale_limits"),
        "scale_limits",
        {"dense_rqa_max_bytes", "allow_dense_rqa_beyond_envelope"},
    )
    diagnostics_cfg = _validate_diagnostics(cfg.get("diagnostics"))

    out_cfg = _require_mapping(cfg.get("output", {}), "output")
    _check_fields(out_cfg, "output", {"dir"})
    output_dir_value = out_cfg.get("dir", cfg.get("output_dir"))
    if output_dir_value is None:
        raise WorkflowError("output.dir (or output_dir) must be set in the config")
    output_dir = Path(str(output_dir_value))
    if not output_dir.is_absolute():
        output_dir = (config_path.parent / output_dir).resolve()
    signal, source = _load_signal(cfg, config_path)
    workflow_t0 = time.perf_counter()
    results: dict[str, Any] = {}
    reliability: dict[str, Any] = {}
    costs: dict[str, Any] = {}
    for diag_cfg in diagnostics_cfg:
        name, result, meta = _run_diagnostic(signal, diag_cfg, cfg)
        results[name] = result
        reliability[name] = meta["reliability"]
        costs[name] = meta["cost"]

    scale_cost = {
        "signal_length_N": int(signal.size),
        "signal_shape": tuple(int(v) for v in signal.shape),
        "workflow_wall_time_seconds": time.perf_counter() - workflow_t0,
        "peak_rss_mb": get_rss_mb(),
        "diagnostics": costs,
    }
    metadata = {
        "config_path": str(config_path),
        "input": source,
        "scale_cost": _json_safe(scale_cost),
        "reliability": reliability,
    }
    results_payload = {"schema_version": "1.0", "diagnostics": results}

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "results": output_dir / "results.json",
        "metadata": output_dir / "metadata.json",
        "summary": output_dir / "summary.md",
    }
    with TemporaryDirectory(dir=output_dir) as staging:
        staged = {key: Path(staging) / path.name for key, path in paths.items()}
        for key, payload in (("results", results_payload), ("metadata", metadata)):
            staged[key].write_text(
                json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        _write_summary(
            staged["summary"],
            config_path=config_path,
            source=source,
            signal=signal,
            diagnostics=results,
            metadata=metadata,
        )
        replace_outputs(staged.values(), output_dir)
    return {"output_dir": output_dir, **paths}
