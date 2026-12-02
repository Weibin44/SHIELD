"""The original image/prompt preprocessing and cached text features."""
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token


def patch_edges():
    starts, ends = [], []
    for i in range(1, 577):
        neighbors = []
        if (i - 1) % 24:
            neighbors.append(i - 1)
        if i % 24:
            neighbors.append(i + 1)
        if i - 24 > 0:
            neighbors.append(i - 24)
        if i + 24 < 577:
            neighbors.append(i + 24)
        starts.extend([i] * len(neighbors))
        ends.extend(neighbors)
    # Preserve edge multiplicities used in the trained GCN.
    return torch.tensor(starts + ends), torch.tensor(ends + starts)


class MemeDataset(Dataset):
    def __init__(self, assets, name, split, tokenizer, processor, features=None):
        self.directory = Path(assets) / "data" / name
        self.rows = json.loads((self.directory / f"{split}.json").read_text())
        self.tokenizer, self.processor = tokenizer, processor
        self.features = features if features is not None else torch.load(
            Path(assets) / "features" / f"{name}.pt", map_location="cpu", weights_only=True)
        self.edge_s, self.edge_e = patch_edges()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        feature = self.features[row["id"]]
        text = row["ocr_text"]
        conv = conv_templates["v1"].copy()
        # Preserve the original training prompt byte-for-byte. The space after
        # the newline affects Llama tokenization and the graph's token offsets.
        conv.append_message(conv.roles[0], "<image>\n " + text + ". Are there false claims?")
        ids = tokenizer_image_token(conv.get_prompt(), self.tokenizer, return_tensors="pt")
        text_ids = self.tokenizer(text, return_tensors="pt", truncation=True,
                                  max_length=2048).input_ids[0]
        with Image.open(self.directory / "images" / row["image"]) as image:
            image = image.convert("RGB")
            width, height = image.size
            if width != height:
                square = Image.new("RGB", (max(width, height),) * 2,
                                   tuple(int(x * 255) for x in self.processor.image_mean))
                square.paste(image, ((max(width, height) - width) // 2,
                                     (max(width, height) - height) // 2))
                image = square
            pixels = self.processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
        result = dict(input_ids=ids[:2048], ocr_text_input_ids=text_ids,
                      labels=torch.tensor(row["label"]), images=pixels,
                      token_embs=feature["last_hidden"],
                      patch_edges_s=self.edge_s, patch_edges_e=self.edge_e)
        if "othering_feats" in feature:
            result["ocr_embs"] = feature["othering_feats"]
        return result


class Collator:
    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id

    def __call__(self, rows):
        result = {}
        for key in rows[0]:
            values = [row[key] for row in rows]
            if key in ("input_ids", "ocr_text_input_ids", "token_embs"):
                result[key] = pad_sequence(values, batch_first=True,
                                          padding_value=0 if key == "token_embs" else self.pad_id)
            else:
                result[key] = torch.stack(values)
        result["attention_mask"] = result["input_ids"].ne(self.pad_id)
        result["ocr_text_attention_mask"] = result["ocr_text_input_ids"].ne(self.pad_id)
        return result
