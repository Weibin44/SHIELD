"""Offline evaluation; one checkpoint and one target dataset per invocation."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import MemeDataset, Collator
from .loading import load_model, checkpoint_state
from .metrics import metrics, PAPER

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(args):
    assets = Path(args.assets).resolve()
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else assets / "checkpoints" / args.dataset
    target = args.target or args.dataset
    config = json.loads((ROOT / "configs" / f"{args.dataset}.json").read_text())
    checkpoint_state(checkpoint)  # fail on missing/wrong weights before allocating the backbone
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use a working GPU host; --device cpu is for slow diagnostics.")
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    started = time.time()
    model, tokenizer, processor = load_model(assets, args.dataset, config, checkpoint, dtype)
    model.to(args.device).eval()
    dataset = MemeDataset(assets, target, args.split, tokenizer, processor)
    total = len(dataset)
    if args.limit:
        dataset.rows = dataset.rows[:args.limit]
    batch_size = args.batch_size or config["eval_batch_size"]
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=Collator(tokenizer))
    probabilities, labels = [], []
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"{args.dataset} -> {target}/{args.split}"):
            labels.extend(batch.pop("labels").tolist())
            batch = {key: value.to(device=args.device, dtype=dtype if value.is_floating_point() else value.dtype)
                     for key, value in batch.items()}
            probabilities.extend(model(**batch)["logits"].float().cpu().view(-1).tolist())
    if len(probabilities) != len(dataset):
        raise RuntimeError("Incomplete inference")
    measured = metrics(labels, probabilities)
    full_test = args.split == "test" and len(dataset) == total and target == args.dataset
    output = Path(args.output or ROOT / "outputs" / f"{args.dataset}_to_{target}_{args.split}")
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = output / "predictions.jsonl"
    with prediction_path.open("w") as stream:
        for row, label, probability in zip(dataset.rows, labels, probabilities):
            stream.write(json.dumps(dict(id=row["id"], image=row["image"], label=label,
                                         probability=probability, prediction=int(probability >= 0.5))) + "\n")
    report = dict(status="complete" if full_test else "diagnostic_or_transfer", dataset=args.dataset,
                  target=target, split=args.split, samples=len(dataset), expected_samples=total,
                  batch_size=batch_size, device=args.device, dtype=str(dtype),
                  metrics=measured, seconds=time.time()-started,
                  torch=torch.__version__, python=platform.python_version(),
                  checkpoint=str(checkpoint),
                  checkpoint_sha256=sha256(checkpoint / "non_lora_trainables.bin"),
                  adapter_sha256=sha256(checkpoint / "Decoder/adapter_model.safetensors"),
                  annotations_sha256=sha256(assets / "data" / target / f"{args.split}.json"),
                  predictions_sha256=sha256(prediction_path))
    if full_test and target in PAPER:
        report["paper_five_run_mean_percent"] = PAPER[target]
        report["delta_percentage_points"] = {
            key: measured[key] * 100 - value for key, value in PAPER[target].items()}
        report["comparison_note"] = "One checkpoint versus five-run mean; this does not reproduce the five-run average."
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["fhm", "harm_c", "harm_p", "recovery", "gossipcop"])
    parser.add_argument("--target", choices=["fhm", "harm_c", "harm_p", "recovery", "gossipcop"])
    parser.add_argument("--assets", default=str(ROOT / "assets"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--limit", type=int, help="Diagnostic subset; never reported as a full reproduction")
    parser.add_argument("--output")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or (args.batch_size is not None and args.batch_size < 1):
        parser.error("limit and batch size must be positive")
    run(args)


if __name__ == "__main__":
    main()
