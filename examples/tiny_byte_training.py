"""Run the CPU byte trainer on a temporary synthetic fixture."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    trainer = Path(__file__).resolve().parents[1] / "research" / "stage02_3_1" / "train.py"
    with TemporaryDirectory() as folder:
        root = Path(folder)
        train = root / "train.txt"
        validation = root / "validation.txt"
        train.write_text("Warm light falls across the table. " * 24, encoding="utf-8")
        validation.write_text("Light crosses the room. " * 12, encoding="utf-8")
        run = root / "run"
        subprocess.run(
            [sys.executable, "-B", str(trainer), "--profile", "debug",
             "--train", str(train), "--val", str(validation), "--out", str(run),
             "--batch", "4", "--threads", "1", "--max-tokens", "64",
             "--eval-tokens", "32", "--eval-every", "4", "--save-every", "4",
             "--log-every", "4", "--sample-tokens", "0"],
            check=True,
        )
        result = json.loads((run / "report.json").read_text(encoding="utf-8"))
        assert result["complete"] and result["step"] == 16 and result["train_tokens"] == 64
        print(f"Synthetic example: {result['step']} updates on {result['train_tokens']} target bytes")


if __name__ == "__main__":
    main()
