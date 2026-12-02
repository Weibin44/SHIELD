"""Train the complete model and export the best validation checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from transformers import Trainer, TrainingArguments, set_seed

from .data import MemeDataset, Collator
from .loading import load_model, PREFIX
from .metrics import metrics

ROOT = Path(__file__).resolve().parents[1]


class ShieldTrainer(Trainer):
    def _save(self, output_dir=None, state_dict=None):
        output = Path(output_dir or self.args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        state = state_dict if state_dict is not None else self.model.state_dict()
        self.model.save_pretrained(output, state_dict=state)
        heads = {name: value.detach().cpu() for name, value in state.items()
                 if not name.removeprefix(PREFIX).startswith(("model.", "lm_head."))}
        torch.save(heads, output / "non_lora_trainables.bin")
        self.tokenizer.save_pretrained(output)
        self.model.config.save_pretrained(output)

    def _load_best_model(self):
        if self.is_deepspeed_enabled:
            super()._load_best_model()
        else:
            # Named PEFT adapters live in Decoder/, not in the checkpoint root.
            self.model.load_adapter(str(Path(self.state.best_model_checkpoint) / "Decoder"),
                                    adapter_name="Decoder", is_trainable=True)
            self.model.set_adapter("Decoder")
        # Restore all classifier/GCN tensors as well as the adapter.
        path = Path(self.state.best_model_checkpoint) / "non_lora_trainables.bin"
        heads = torch.load(path, map_location="cpu", weights_only=True)
        if self.is_deepspeed_enabled:
            import deepspeed
            for name, parameter in self.model.named_parameters():
                if name in heads:
                    with deepspeed.zero.GatheredParameters([parameter], modifier_rank=0):
                        if self.args.process_index == 0:
                            parameter.data.copy_(heads[name].to(parameter.device, parameter.dtype))
        else:
            self.model.load_state_dict(heads, strict=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["fhm", "harm_c", "harm_p", "recovery", "gossipcop"])
    parser.add_argument("--assets", default=str(ROOT / "assets"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output")
    parser.add_argument("--deepspeed")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a working CUDA environment")
    config = json.loads((ROOT / "configs" / f"{args.dataset}.json").read_text())
    output = Path(args.output or ROOT / "outputs" / f"train_{args.dataset}_seed{args.seed}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Training output must be empty: {output}")
    set_seed(args.seed)
    # Load on CPU before TrainingArguments enables ZeRO-3 initialization.
    model, tokenizer, processor = load_model(args.assets, args.dataset, config)
    training = TrainingArguments(
        output_dir=str(output), num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["train_batch_size"],
        per_device_eval_batch_size=config["eval_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        evaluation_strategy="steps", save_strategy="steps",
        eval_steps=config["eval_steps"], save_steps=config["eval_steps"],
        learning_rate=config["learning_rate"], weight_decay=config["weight_decay"],
        warmup_ratio=config["warmup_ratio"], lr_scheduler_type="cosine",
        load_best_model_at_end=True, metric_for_best_model="selection_score", greater_is_better=True,
        remove_unused_columns=False, label_names=["labels"], fp16=True,
        gradient_checkpointing=True, save_total_limit=2, report_to="none", logging_steps=1,
        seed=args.seed, deepspeed=args.deepspeed, ddp_find_unused_parameters=True)
    # Keep trainable parameters in FP32 for AMP/GradScaler and ZeRO optimizer state.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    model.enable_input_require_grads()
    train_data = MemeDataset(args.assets, args.dataset, "train", tokenizer, processor)
    validation = MemeDataset(args.assets, args.dataset, "val", tokenizer, processor, train_data.features)

    def compute_metrics(prediction):
        result = metrics(prediction.label_ids, prediction.predictions)
        result["selection_score"] = result["accuracy"] + result["macro_f1"]
        if args.dataset in ("fhm", "harm_c", "harm_p"):
            result["selection_score"] += result["auc"]
        return result

    trainer = ShieldTrainer(model=model, tokenizer=tokenizer, args=training,
                            train_dataset=train_data, eval_dataset=validation,
                            data_collator=Collator(tokenizer), compute_metrics=compute_metrics)
    trainer.train()
    trainer.save_model(str(output / "best"))
    trainer.save_state()
    if trainer.is_world_process_zero():
        (output / "best/selection.json").write_text(json.dumps(dict(
            best_checkpoint=trainer.state.best_model_checkpoint,
            best_validation_score=trainer.state.best_metric, seed=args.seed,
            configuration=config), indent=2) + "\n")


if __name__ == "__main__":
    main()
