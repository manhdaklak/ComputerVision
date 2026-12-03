"""Fine-tune RF-DETR on a COCO dataset, export it to ONNX, and write the engine's model spec.

Runs in a training environment (``pip install -r training/requirements.txt``; a GPU on
Kaggle or a workstation), not in the engine's venv. The dataset comes from
``vision-dataset-coco``. Output, in ``--output``:

- ``<model-id>.onnx`` and ``<model-id>.yaml``: copy both into the engine's
  ``config/models`` folder; the spec carries the checksum, input size, normalisation and
  labels the engine needs.
- ``train/``: RF-DETR's checkpoints and logs.

Only the Nano, Small, Medium and Large sizes are offered: their weights are Apache-2.0,
whereas the other sizes are under Roboflow's Platform Model License.

Usage::

    python training/train_rfdetr.py --data data/parts-coco --model-id parts --size small \
        --epochs 50 --output runs/parts
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import onnxruntime as ort
import yaml

SIZES = ("nano", "small", "medium", "large")
ANNOTATIONS_FILE = "_annotations.coco.json"
BACKGROUND = "__background__"
# RF-DETR feeds the network RGB pixels in [0, 1], normalised with the ImageNet statistics,
# resized to the square resolution without keeping the aspect ratio.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
BOXES, LOGITS = "dets", "labels"


def dataset_classes(data: Path) -> list[str]:
    """Class names in channel order: RF-DETR maps category ids to indices in id order."""
    content = json.loads((data / "train" / ANNOTATIONS_FILE).read_text(encoding="utf-8"))
    categories = sorted(content["categories"], key=lambda category: int(category["id"]))
    return [str(category["name"]) for category in categories]


def model_spec(onnx_file: Path, model_id: str, version: int, classes: list[str]) -> dict[str, Any]:
    """The engine's spec for an exported model, read from the ONNX graph itself."""
    session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    [model_input] = session.get_inputs()
    _, channels, height, width = model_input.shape
    outputs = {output.name: output.shape for output in session.get_outputs()}
    if channels != 3 or not isinstance(height, int) or not isinstance(width, int):
        raise ValueError(f"unexpected model input {model_input.shape}; export with a fixed size")
    if BOXES not in outputs or LOGITS not in outputs:
        raise ValueError(f"expected outputs '{BOXES}' and '{LOGITS}', found {list(outputs)}")
    channel_count = outputs[LOGITS][-1]
    if not isinstance(channel_count, int) or channel_count < len(classes):
        raise ValueError(f"{channel_count} class channels cannot hold {len(classes)} classes")
    # Channels beyond the classes (RF-DETR's no-object channel) are never reported.
    extra = channel_count - len(classes)
    labels = classes + ([BACKGROUND] if extra == 1 else [f"__unused_{i}__" for i in range(extra)])
    return {
        "id": model_id,
        "version": version,
        "path": onnx_file.name,
        "sha256": hashlib.sha256(onnx_file.read_bytes()).hexdigest(),
        "input": {
            "width": width,
            "height": height,
            "color": "rgb",
            "letterbox": False,
            "scale": 1 / 255,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
        "output_format": "detr",
        "outputs": {"boxes": BOXES, "logits": LOGITS},
        "labels": labels,
    }


def write_spec(spec: dict[str, Any], folder: Path) -> Path:
    path = folder / f"{spec['id']}.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return path


def train(args: argparse.Namespace) -> Path:
    """Train, then export the best checkpoint; returns the exported ONNX file."""
    # Imported here so the spec helpers above work without PyTorch.
    import rfdetr

    model_class = {
        "nano": rfdetr.RFDETRNano,
        "small": rfdetr.RFDETRSmall,
        "medium": rfdetr.RFDETRMedium,
        "large": rfdetr.RFDETRLarge,
    }[args.size]
    run = args.output / "train"
    options: dict[str, Any] = {
        "dataset_dir": str(args.data),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum,
        "lr": args.lr,
        "output_dir": str(run),
        "num_workers": args.workers,
    }
    if args.device:
        options["device"] = args.device
    model_class(**({"resolution": args.resolution} if args.resolution else {})).train(**options)

    best = run / "checkpoint_best_total.pth"
    if not best.is_file():
        raise FileNotFoundError(f"training wrote no {best.name} in {run}")
    trained = rfdetr.RFDETR.from_checkpoint(best)
    exported = Path(trained.export(output_dir=str(args.output / "export"), verbose=False))
    target = args.output / f"{args.model_id}.onnx"
    shutil.copyfile(exported, target)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="COCO folder (train/, valid/).")
    parser.add_argument("--model-id", required=True, help="Id the engine's pipelines use.")
    parser.add_argument("--version", type=int, default=1, help="Model version in the spec.")
    parser.add_argument("--size", choices=SIZES, default="small")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4, help="Effective batch = batch x this.")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--resolution", type=int, help="Square input size (default per size).")
    parser.add_argument("--workers", type=int, default=2, help="Data loader workers.")
    parser.add_argument("--device", help="cuda, cpu or mps (default: automatic).")
    parser.add_argument("--output", type=Path, required=True, help="Run folder.")
    args = parser.parse_args(argv)
    # RF-DETR prints its metric tables with box-drawing characters; on Windows a console or
    # redirected log in a legacy code page would otherwise stop training at the first eval.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    classes = dataset_classes(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    onnx_file = train(args)
    spec_file = write_spec(model_spec(onnx_file, args.model_id, args.version, classes), args.output)
    print(f"model: {onnx_file}\nspec:  {spec_file}\nCopy both into the engine's config/models.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
