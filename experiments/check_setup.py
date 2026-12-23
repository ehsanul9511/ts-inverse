"""Validate a fresh checkout without remote logging or model training."""
import argparse
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryFile

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=os.getenv("TS_DATA_DIR") or ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=os.getenv("TS_OUTPUT_DIR") or ROOT / "outputs")
    args = parser.parse_args()
    data = args.data_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryFile(dir=output) as probe:
        probe.write(b"check")
    for line in (ROOT / "data" / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = data / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or changed dataset {path}. See data/README.md.")
    import torch
    import pi_eval.property_inference
    from ts_inverse.workers import AttackTSInverseWorker
    from ts_inverse.datahandler import get_ett_dataset, get_beijing_dataset
    from configs import settings

    print("PyTorch", torch.__version__, "CUDA available", torch.cuda.is_available())
    for module in ("hdbscan", "pycatch22", "timm"):
        print(module, "available" if find_spec(module) else "optional, absent")
    for name in ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Beijing"):
        _, _, datasets, _ = settings(name, data, output, "cpu", "none")
        root = datasets[0]["root_path"]
        splits = (get_beijing_dataset(root_path=root) if name == "Beijing"
                  else get_ett_dataset(dataset=name, root_path=root))
        for split in splits:
            if len(split) != (12 if name == "Beijing" else 1):
                raise ValueError(f"Unexpected station count for {name}")
            for dataset in split:
                if not len(dataset) or not all(torch.isfinite(torch.as_tensor(x)).all() for x in dataset[0]):
                    raise ValueError(f"Invalid first window for {name}")
    print("Checks passed. The default experiment needs no pretrained checkpoint.")


if __name__ == "__main__":
    main()
