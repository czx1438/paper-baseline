from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import torch


ROOT = Path(".").resolve()

MODEL_FILE = ROOT / "TransModels/XCATCandidateAwareResidualRouterV2_1.py"
V1_MODEL_FILE = ROOT / "TransModels/XCATSpatialAdaptivePreserveCorrectV1.py"

TRAIN_FILE = ROOT / "train_xcat_candidate_aware_residual_router_v2_1.py"
NGF_TRAIN_FILE = ROOT / "train_xcat_candidate_aware_residual_router_v2_1_ms_ngf_objective_v1.py"

RUNTIME_FILE = ROOT / "xcat_registration_runtime_v1.py"
GRAPH_FILE = ROOT / "xcat_phase_graph_common_v1.py"

CKPT = (
    ROOT
    / "logs/XCAT_Fair10K_CandidateAwareResidualRouterV2_1_MSNGF1_V1"
    / "v2_swin_context_r1/step_008750.pth"
)

VAL_JSON = (
    ROOT
    / "logs/XCAT_Fair10K_CandidateAwareResidualRouterV2_1_MSNGF1_V1"
    / "v2_swin_context_r1/validation_step_008750.json"
)

OUT_DIR = ROOT / "logs/XCAT_V2_1_FrozenCorrectionDiagnosticV1"
OUT_JSON = OUT_DIR / "preflight_contract.json"


REQUIRED_FILES = [
    MODEL_FILE,
    V1_MODEL_FILE,
    TRAIN_FILE,
    NGF_TRAIN_FILE,
    RUNTIME_FILE,
    GRAPH_FILE,
    CKPT,
    VAL_JSON,
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def extract_state_dict(payload):
    if not isinstance(payload, dict):
        raise TypeError(f"checkpoint payload must be dict, got {type(payload)}")

    candidates = [
        "model_state_dict",
        "state_dict",
        "registration_state_dict",
        "network_state_dict",
        "model",
    ]

    for key in candidates:
        value = payload.get(key)
        if (
            isinstance(value, dict)
            and value
            and all(torch.is_tensor(v) for v in value.values())
        ):
            return key, value

    if payload and all(torch.is_tensor(v) for v in payload.values()):
        return "<root>", payload

    tensor_dicts = []
    for key, value in payload.items():
        if (
            isinstance(value, dict)
            and value
            and all(torch.is_tensor(v) for v in value.values())
        ):
            tensor_dicts.append((key, value))

    if len(tensor_dicts) == 1:
        return tensor_dicts[0]

    raise RuntimeError(
        "Could not identify unique model state_dict. "
        f"Top-level keys={sorted(payload.keys())}"
    )


def source_matches(path: Path, patterns):
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    regex = re.compile("|".join(f"(?:{p})" for p in patterns), re.I)

    result = []
    for i, line in enumerate(lines, 1):
        if regex.search(line):
            result.append({
                "line": i,
                "text": line.rstrip(),
            })
    return result


def ast_inventory(path: Path):
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))

    classes = []
    functions = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            classes.append({
                "name": node.name,
                "line": node.lineno,
                "methods": [
                    n.name for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ],
            })

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = []
            for arg in node.args.args:
                args.append(arg.arg)
            functions.append({
                "name": node.name,
                "line": node.lineno,
                "args": args,
            })

    classes.sort(key=lambda x: x["line"])
    functions.sort(key=lambda x: x["line"])
    return {
        "classes": classes,
        "functions": functions,
    }


def print_matches(title, path, matches, max_lines=160):
    print("\n" + "=" * 110)
    print(title)
    print(path)
    print("=" * 110)

    if not matches:
        print("<NO MATCHES>")
        return

    if len(matches) > max_lines:
        print(
            f"[INFO] {len(matches)} matches; "
            f"showing first {max_lines}"
        )

    for row in matches[:max_lines]:
        print(f"{row['line']:5d}: {row['text']}")


def main():
    print("=" * 110)
    print("XCAT V2.1 Frozen Correction Diagnostic - CONTRACT PREFLIGHT V1")
    print("ROOT:", ROOT)
    print("=" * 110)

    missing = [str(p) for p in REQUIRED_FILES if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required files missing:\n  " + "\n  ".join(missing)
        )

    # ----------------------------------------------------------
    # 1. Provenance
    # ----------------------------------------------------------
    file_hashes = {}
    print("\n[1] SOURCE / CHECKPOINT SHA256")

    for path in REQUIRED_FILES:
        digest = sha256(path)
        file_hashes[str(path.relative_to(ROOT))] = digest
        print(f"{digest}  {path.relative_to(ROOT)}")

    # ----------------------------------------------------------
    # 2. Checkpoint structure
    # ----------------------------------------------------------
    print("\n[2] CHECKPOINT STRUCTURE")

    payload = safe_torch_load(CKPT)
    if not isinstance(payload, dict):
        raise RuntimeError("Checkpoint is not a dictionary.")

    print("Top-level keys:")
    for key in sorted(payload.keys()):
        value = payload[key]
        if torch.is_tensor(value):
            desc = f"Tensor{tuple(value.shape)} {value.dtype}"
        elif isinstance(value, dict):
            desc = f"dict[{len(value)}]"
        else:
            desc = repr(value)
            if len(desc) > 180:
                desc = desc[:180] + "..."
        print(f"  {key:40s} {desc}")

    state_key, state = extract_state_dict(payload)

    print("\nResolved model state dict key:", state_key)
    print("State tensors:", len(state))

    important_state = []
    state_pattern = re.compile(
        r"expert|router|candidate|correction|reg_head|"
        r"velocity|integr|vecint|flow|svf",
        re.I,
    )

    for key, value in state.items():
        if state_pattern.search(key):
            important_state.append({
                "key": key,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            })

    print("\nRelevant state_dict tensors:")
    for row in important_state:
        print(
            f"  {row['key']:80s} "
            f"{str(tuple(row['shape'])):24s} "
            f"{row['dtype']}"
        )

    # ----------------------------------------------------------
    # 3. Options contract
    # ----------------------------------------------------------
    options = payload.get("options", {})
    print("\n[3] CHECKPOINT OPTIONS")

    if not isinstance(options, dict):
        print("options is not a dict:", type(options))
        options = {}

    important_options = [
        "step",
        "seed",
        "data_seed",
        "graph_mode",
        "bs",
        "lr",
        "beta",
        "smth_labda",
        "inverse_w",
        "t_enc",
        "candidate_chunk",
        "fg_thr",
        "integration_steps",
        "velocity_limit",
        "grad_clip",
        "descriptor_method",
        "loss_type",
    ]

    for key in important_options:
        value = payload.get(key, options.get(key, "<missing>"))
        print(f"  {key:30s}: {value}")

    # Hard scientific expectations.
    integration_steps = payload.get(
        "integration_steps",
        options.get("integration_steps"),
    )
    velocity_limit = payload.get(
        "velocity_limit",
        options.get("velocity_limit"),
    )

    if integration_steps is not None and int(integration_steps) != 6:
        raise RuntimeError(
            f"Unexpected integration_steps={integration_steps}; expected 6"
        )

    if velocity_limit is not None:
        if abs(float(velocity_limit) - 0.25) > 1e-12:
            raise RuntimeError(
                f"Unexpected velocity_limit={velocity_limit}; expected 0.25"
            )

    # ----------------------------------------------------------
    # 4. Validation identity
    # ----------------------------------------------------------
    print("\n[4] VALIDATION JSON")

    validation = json.loads(VAL_JSON.read_text(encoding="utf-8"))
    summary = validation.get("summary", validation)

    for key in [
        "step",
        "method",
        "graph_mode",
        "pairs",
        "large_motion_pairs",
        "large_motion_threshold_centroid_px",
        "heart_dice",
        "large_motion_heart_dice",
        "base_heart_dice",
        "large_motion_base_heart_dice",
    ]:
        if key in summary:
            print(f"  {key:40s}: {summary[key]}")

    if int(summary.get("step", -1)) != 8750:
        raise RuntimeError(
            f"Validation step mismatch: {summary.get('step')}"
        )

    if int(summary.get("pairs", 171)) != 171:
        raise RuntimeError(
            f"Validation pair count mismatch: {summary.get('pairs')}"
        )

    if int(summary.get("large_motion_pairs", 43)) != 43:
        raise RuntimeError(
            "Large-motion pair count mismatch: "
            f"{summary.get('large_motion_pairs')}"
        )

    threshold = summary.get(
        "large_motion_threshold_centroid_px",
        21.540577046975454,
    )
    if abs(float(threshold) - 21.540577046975454) > 1e-12:
        raise RuntimeError(
            f"Large-motion threshold mismatch: {threshold}"
        )

    # ----------------------------------------------------------
    # 5. AST inventories
    # ----------------------------------------------------------
    inventories = {}

    for path in [
        MODEL_FILE,
        V1_MODEL_FILE,
        TRAIN_FILE,
        NGF_TRAIN_FILE,
        RUNTIME_FILE,
        GRAPH_FILE,
    ]:
        inv = ast_inventory(path)
        inventories[str(path.relative_to(ROOT))] = inv

        print("\n" + "=" * 110)
        print("AST INVENTORY:", path.relative_to(ROOT))
        print("=" * 110)

        print("Classes:")
        for cls in inv["classes"]:
            print(
                f"  line {cls['line']:5d}  "
                f"{cls['name']} "
                f"methods={cls['methods']}"
            )

        print("Relevant functions:")
        relevant = re.compile(
            r"load|build|forward|integr|scal|squar|"
            r"valid|eval|warp|metric|jacob|ncc|ngf|"
            r"mask|velocity|flow|router|expert|correct",
            re.I,
        )
        for fn in inv["functions"]:
            if relevant.search(fn["name"]):
                print(
                    f"  line {fn['line']:5d}  "
                    f"{fn['name']}({', '.join(fn['args'])})"
                )

    # ----------------------------------------------------------
    # 6. Critical source lines
    # ----------------------------------------------------------
    model_patterns = [
        r"expert",
        r"router",
        r"candidate",
        r"correction",
        r"reg_head",
        r"tanh",
        r"velocity",
        r"v_base",
        r"v_final",
        r"delta",
        r"integr",
        r"flow",
        r"displacement",
        r"return",
    ]

    runtime_patterns = [
        r"integr",
        r"scal",
        r"squar",
        r"SpatialTransform",
        r"warp",
        r"displacement",
        r"velocity",
        r"jacob",
        r"foreground",
        r"mask",
        r"return",
    ]

    train_patterns = [
        r"def evaluate",
        r"def validate",
        r"validation",
        r"load_",
        r"build_",
        r"model\(",
        r"output\[",
        r"base_",
        r"final_",
        r"velocity",
        r"displacement",
        r"heart",
        r"liver",
        r"large_motion",
        r"patient",
        r"mask",
    ]

    critical_matches = {}

    for title, path, patterns in [
        ("V2.1 MODEL CRITICAL LINES", MODEL_FILE, model_patterns),
        ("V1 MODEL CRITICAL LINES", V1_MODEL_FILE, model_patterns),
        ("RUNTIME CRITICAL LINES", RUNTIME_FILE, runtime_patterns),
        ("V2.1 TRAIN CRITICAL LINES", TRAIN_FILE, train_patterns),
        ("MS-NGF TRAIN CRITICAL LINES", NGF_TRAIN_FILE, train_patterns),
    ]:
        matches = source_matches(path, patterns)
        critical_matches[str(path.relative_to(ROOT))] = matches
        print_matches(title, path.relative_to(ROOT), matches)

    # ----------------------------------------------------------
    # 7. Explicit locked-test source scan
    # ----------------------------------------------------------
    print("\n[7] PATIENT4 / TEST ACCESS SOURCE SCAN")

    patient4_hits = {}
    for path in [
        MODEL_FILE,
        V1_MODEL_FILE,
        TRAIN_FILE,
        NGF_TRAIN_FILE,
        RUNTIME_FILE,
        GRAPH_FILE,
    ]:
        hits = source_matches(
            path,
            [
                r"patient4",
                r"patient\s*==\s*4",
                r"patient\s*=\s*4",
                r"test.*\[4\]",
                r"locked.*4",
            ],
        )
        patient4_hits[str(path.relative_to(ROOT))] = hits

        if hits:
            print(f"\n{path.relative_to(ROOT)}")
            for row in hits:
                print(f"  {row['line']:5d}: {row['text']}")

    print(
        "\nNOTE: this preflight itself reads NO dataset at all, "
        "so patient4 cannot be accessed by this script."
    )

    # ----------------------------------------------------------
    # 8. Save report
    # ----------------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "version": "XCATV2_1FrozenCorrectionDiagnosticContractPreflightV1.0",
        "root": str(ROOT),
        "checkpoint": str(CKPT),
        "validation": str(VAL_JSON),
        "file_sha256": file_hashes,
        "checkpoint_top_level_keys": sorted(payload.keys()),
        "state_dict_key": state_key,
        "important_state_tensors": important_state,
        "options": options,
        "validation_summary": {
            key: summary.get(key)
            for key in [
                "step",
                "method",
                "graph_mode",
                "pairs",
                "large_motion_pairs",
                "large_motion_threshold_centroid_px",
                "heart_dice",
                "large_motion_heart_dice",
                "base_heart_dice",
                "large_motion_base_heart_dice",
            ]
        },
        "ast_inventory": inventories,
        "critical_matches": critical_matches,
        "patient4_source_hits": patient4_hits,
        "dataset_read_by_preflight": False,
    }

    OUT_JSON.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print("\n" + "=" * 110)
    print("[PASS] CONTRACT PREFLIGHT COMPLETED")
    print("Report:", OUT_JSON)
    print("No dataset was read.")
    print("No checkpoint or training file was modified.")
    print("=" * 110)


if __name__ == "__main__":
    main()
