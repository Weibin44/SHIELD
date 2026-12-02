"""Load adapters and classification parameters without silently missing tensors."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import PeftModel, LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import AutoTokenizer
from llava.model import LlavaLlamaForCausalLM

PREFIX = "base_model.model."


def checkpoint_state(directory):
    directory = Path(directory)
    filename = directory / "non_lora_trainables.bin"
    if not filename.is_file():
        raise FileNotFoundError(f"Missing classification weights: {filename}")
    raw = torch.load(filename, map_location="cpu", weights_only=True)
    state = {key.removeprefix(PREFIX): value for key, value in raw.items()}
    required = ["myfc1.weight", "predict.weight", "image_map.weight", "ocr_token_map.weight",
                "hateful_map.weight", "conv1.lin.weight", "conv_linear.weight"]
    missing = [key for key in required if key not in state]
    if missing:
        raise ValueError(f"Incomplete SHIELD checkpoint: {missing}")
    dim = state["myfc1.weight"].shape[0]
    false_dim = state["image_map.weight"].shape[0]
    g_dim, g_in = state["conv1.lin.weight"].shape
    g_out = state["conv_linear.weight"].shape[0]
    input_dim = state["myfc1.weight"].shape[1]
    extra = input_dim - (dim + false_dim + g_out)
    if extra not in (0, 64) or g_in != false_dim:
        raise ValueError("Checkpoint is an ablation or an unsupported architecture; refusing to guess")
    return state, dict(dim=dim, false_dim_override=false_dim, g_dim_override=g_dim,
                       g_out_override=g_out, myfc1_in_override=input_dim), extra


def load_model(assets, dataset, configuration, checkpoint=None, dtype=torch.float16):
    assets = Path(assets)
    backbone = assets / "models/llama-2-7b-chat"
    state = None
    dims = dict(configuration["architecture"])
    if checkpoint:
        state, dims, _ = checkpoint_state(checkpoint)
    model = LlavaLlamaForCausalLM.from_pretrained(
        backbone, local_files_only=True, torch_dtype=dtype,
        attn_implementation="eager", low_cpu_mem_usage=True,
        data_name=dataset, k=configuration["k"],
        drop1=configuration["drop1"], drop2=configuration["drop2"], **dims)
    model.config.use_cache = False
    model.build_GCN()
    model.config.tokenizer_padding_side = "right"
    model.config.tokenizer_model_max_length = 2048
    model.config.tune_mm_mlp_adapter = False
    model.config.mm_use_im_start_end = False
    model.config.image_aspect_ratio = "pad"
    model.to(dtype=dtype)
    if checkpoint:
        # Validate every classification tensor before copying anything.
        expected = {k for k in model.state_dict() if not k.startswith(("model.", "lm_head."))}
        if set(state) != expected:
            raise ValueError(f"Head key mismatch: missing={expected-set(state)}, extra={set(state)-expected}")
        model.load_state_dict(state, strict=False)  # only frozen backbone keys may be absent
        adapter_path = Path(checkpoint) / "Decoder"
        saved_adapter = load_file(str(adapter_path / "adapter_model.safetensors"))
        model = PeftModel.from_pretrained(model, adapter_path, adapter_name="Decoder", is_trainable=False)
        actual = {key.replace(".Decoder.", "."): value for key, value in model.state_dict().items()
                  if ".lora_" in key}
        if set(actual) != set(saved_adapter):
            raise ValueError(f"Adapter key mismatch: missing={set(saved_adapter)-set(actual)}, extra={set(actual)-set(saved_adapter)}")
        for key, value in saved_adapter.items():
            if not torch.equal(actual[key].cpu(), value.to(actual[key].dtype)):
                raise ValueError(f"Adapter tensor did not load: {key}")
    else:
        model = get_peft_model(model, LoraConfig(
            r=128, lora_alpha=configuration["lora_alpha"], lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none", task_type="CAUSAL_LM"), adapter_name="Decoder")
        for name, parameter in model.named_parameters():
            relative = name.removeprefix(PREFIX)
            parameter.requires_grad = "lora_" in name or not relative.startswith(("model.", "lm_head."))
    # Attach LoRA BEFORE CLIP. Its q_proj/k_proj/v_proj layers must remain frozen
    # and must not acquire randomly initialized adapters absent from the checkpoint.
    base = model.get_base_model()
    base.get_model().initialize_vision_modules(SimpleNamespace(
        vision_tower=str(assets / "models/clip-vit-large-patch14-336"),
        mm_vision_select_layer=-2, mm_vision_select_feature="cls_patch",
        pretrain_mm_mlp_adapter=str(assets / "models/mm_projector.bin"),
        mm_projector_type="linear", mm_patch_merge_type="flat",
        visual_projection=str(assets / "models/visual_projection.pth")))
    for module in [base.get_vision_tower(), base.get_model().mm_projector, base.get_model().projector]:
        module.requires_grad_(False)
    model.to(dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(backbone, use_fast=False, local_files_only=True,
                                              padding_side="right", model_max_length=2048)
    tokenizer.pad_token = tokenizer.unk_token
    return model, tokenizer, model.get_base_model().get_vision_tower().image_processor
