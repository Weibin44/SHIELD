# SHIELD

Code for [Unpacking Hateful Memes: Presupposed Context and False Claims](https://arxiv.org/abs/2510.09935).

## Setup

Use Python 3.10 and CUDA.

```sh
sh scripts/setup.sh
. .venv/bin/activate
```

## Data and weights

Download the [resources](https://drive.google.com/drive/folders/1jrB-csqckTSWdwP5bl_z8WXrWAzmXTi4)
and extract the `.tar.gz` archives in the repository root.
FHM inference requires `data-fhm.tar.gz`, `fhm-checkpoint.tar.gz`,
`llama-2-7b-chat.tar.gz`, and `vision-models.tar.gz`.

```text
assets/
  data/<dataset>/{train,val,test}.json
  data/<dataset>/images/...
  features/<dataset>.pt
  models/{llama-2-7b-chat,clip-vit-large-patch14-336}/...
  models/{mm_projector.bin,visual_projection.pth}
  checkpoints/fhm/{non_lora_trainables.bin,Decoder/...}
```

Dataset names: `fhm`, `harm_c`, `harm_p`, `recovery`, `gossipcop`.
`assets/` and `outputs/` are excluded from Git.

## Training

| Dataset | Command |
|---|---|
| FHM | `sh scripts/train_fhm.sh` |
| Harm-C | `sh scripts/train_harm_c.sh` |
| Harm-P | `sh scripts/train_harm_p.sh` |
| ReCOVery | `sh scripts/train_recovery.sh` |
| GossipCop | `sh scripts/train_gossipcop.sh` |

Training defaults to 10 GPUs; override with `GPUS=N`. Use `--seed N` for independent
runs. The best validation checkpoint is saved under `outputs/`.

## FHM inference

```sh
sh scripts/infer_fhm.sh
```

On 3,140 test samples: **86.97 AUC / 79.81 accuracy / 78.66 macro-F1 (%)**.
The paper reports five-run means of 87.51 / 80.12 / 79.14.
Results are saved to `outputs/fhm_to_fhm_test/`.

Source: Apache-2.0 (`LICENSE`, `NOTICE`). Data and weights retain their respective terms.
