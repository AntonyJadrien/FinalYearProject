import os
import json
import torch
from pathlib import Path
import ezkl

if "HOME" not in os.environ:
    os.environ["HOME"] = os.environ.get("USERPROFILE", str(Path.home()))

from src.models.config import ModelConfig
from src.models.intrusion_model import IntrusionModel
from src.data.unsw_config import UNSW_CLASS_NAMES
from src.zkp.export_onnx import export_model_to_onnx
from src.zkp.config import ZKPConfig
from src.zkp.verifier import ZKPVerifier

print("Initializing UNSW-NB15 IntrusionModel...")
cfg = ModelConfig(input_dim=194, seq_len=10, num_classes=10, class_mapping=UNSW_CLASS_NAMES)
model = IntrusionModel(cfg)
gm_path = Path("artifacts/global_model_unsw_nb15.pt")
if gm_path.exists():
    print(f"Loading trained weights from {gm_path}...")
    sd = torch.load(gm_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd if "model_state_dict" not in sd else sd["model_state_dict"])
model.eval()

out_dir = Path("artifacts/zkp_unsw_nb15")
out_dir.mkdir(parents=True, exist_ok=True)

onnx_path = out_dir / "unsw_intrusion.onnx"
settings_path = out_dir / "settings.json"
compiled_path = out_dir / "circuit.compiled"
input_path = out_dir / "input.json"
witness_path = out_dir / "witness.json"
pk_path = out_dir / "key.pk"
vk_path = out_dir / "key.vk"
srs_path = out_dir / "kzg.srs"
proof_path = out_dir / "proof_unsw_model.json"

# Copy SRS from zkp_real_fixed if present to save time
existing_srs = Path("artifacts/zkp_real_fixed/kzg.srs")
if existing_srs.exists() and not srs_path.exists():
    import shutil
    shutil.copy(existing_srs, srs_path)
    print(f"Copied existing KZG SRS from {existing_srs} to {srs_path}")

input_shape = (1, 10, 194)
if not (settings_path.exists() and compiled_path.exists() and proof_path.exists()):
    print(f"Exporting ONNX model to {onnx_path}...")
    export_model_to_onnx(model, input_shape, onnx_path)
    assert onnx_path.exists()

    print("Generating ezkl circuit settings...")
    run_args = ezkl.PyRunArgs()
    run_args.input_visibility = "private"
    run_args.param_visibility = "private"
    run_args.output_visibility = "public"
    run_args.input_scale = 7
    run_args.param_scale = 7
    run_args.variables = [("batch_size", 1)]

    ezkl.gen_settings(str(onnx_path), str(settings_path), py_run_args=run_args)
    assert settings_path.exists()

    with open(settings_path) as f:
        s_json = json.load(f)
    logrows = s_json.get("run_args", {}).get("logrows", 17)
    print(f"Calibrated circuit logrows: {logrows}")

    print("Compiling circuit bytecode...")
    ezkl.compile_circuit(str(onnx_path), str(compiled_path), str(settings_path))
    assert compiled_path.exists()
else:
    print(f"Using existing compiled circuit and settings from: {out_dir}")

# Verify SRS has enough logrows
if not srs_path.exists():
    print(f"Generating KZG SRS with logrows {logrows}...")
    ezkl.gen_srs(str(srs_path), logrows)

if not (vk_path.exists() and pk_path.exists()):
    print("Generating pk and vk keys via ezkl.setup...")
    ezkl.setup(
        model=str(compiled_path),
        vk_path=str(vk_path),
        pk_path=str(pk_path),
        srs_path=str(srs_path),
    )
    print("ezkl.setup completed successfully!")
else:
    print(f"Using existing proving and verifying keys from: {out_dir}")
assert vk_path.exists()
assert pk_path.exists()

print("Creating input witness data...")
import pandas as pd
from src.data.unsw_preprocessing import UNSWDataPreprocessor
prep_path = Path("artifacts/unsw_preprocessor.pkl")
test_csv = Path("data/raw/unsw_nb15/UNSW_NB15_testing-set.csv")
if prep_path.exists() and test_csv.exists():
    prep = UNSWDataPreprocessor.load(prep_path)
    df_sample = pd.read_csv(test_csv, nrows=10)
    feat, _ = prep.transform(df_sample, has_labels=False)
    witness_tensor = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)
    print("Loaded 10-step sequence from real UNSW-NB15 test data.")
else:
    witness_tensor = torch.randn(*input_shape)
data_dict = {"input_data": [witness_tensor.flatten().tolist()]}
with open(input_path, "w") as f:
    json.dump(data_dict, f)

if not witness_path.exists():
    print("Generating witness...")
    ezkl.gen_witness(str(input_path), str(compiled_path), str(witness_path))
assert witness_path.exists()

if not proof_path.exists():
    print("Generating cryptographic proof...")
    ezkl.prove(
        witness=str(witness_path),
        model=str(compiled_path),
        pk_path=str(pk_path),
        proof_path=str(proof_path),
        srs_path=str(srs_path),
    )
    print(f"Proof successfully generated at: {proof_path}")
else:
    print(f"Using existing proof at: {proof_path}")
assert proof_path.exists()

print("Running ZKP verification...")
verifier = ZKPVerifier(settings_path=settings_path, vk_path=vk_path, srs_path=srs_path)
is_valid = verifier.verify_proof(proof_path, client_id="unsw_test")
print(f"ZKP VERIFICATION RESULT: {is_valid}")
assert is_valid is True

print("Testing tamper detection...")
tampered_proof_path = out_dir / "proof_tampered.json"
with open(proof_path) as f:
    p_data = json.load(f)

if "proof" in p_data and isinstance(p_data["proof"], list):
    p_data["proof"][0] = (p_data["proof"][0] + 1) % 256
elif "proof" in p_data and isinstance(p_data["proof"], str):
    t_chars = list(p_data["proof"])
    t_chars[10] = "0" if t_chars[10] != "0" else "1"
    p_data["proof"] = "".join(t_chars)

with open(tampered_proof_path, "w") as f:
    json.dump(p_data, f)

tamper_valid = verifier.verify_proof(tampered_proof_path, client_id="tampered_test")
print(f"Tampered proof valid: {tamper_valid} (Should be False)")
assert tamper_valid is False
print("ALL ZKP TESTS FOR UNSW-NB15 PASSED COMPLETELY!")
