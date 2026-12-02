# Adapted from LLaVA; Copyright 2023 Haotian Liu. Apache-2.0.
from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, LlamaModel, LlamaForCausalLM, AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast, SequenceClassifierOutputWithPast
from transformers.generation.utils import GenerateOutput
from ..llava_arch import LlavaMetaModel, LlavaMetaForCausalLM
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from llava.mm_utils import get_anyres_image_grid_shape
from llava.constants import IMAGE_TOKEN_INDEX
from torch_geometric.nn import GCNConv, global_mean_pool, GATConv, global_add_pool
from torch_geometric.data import Data, Batch

class LlavaConfig(LlamaConfig):
    model_type = 'llava_llama'

class LlavaLlamaModel(LlavaMetaModel, LlamaModel):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        super(LlavaLlamaModel, self).__init__(config)
from peft import LoraConfig, get_peft_model
from collections import OrderedDict

class LlavaLlamaForCausalLM(LlamaForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaConfig

    def __init__(self, config, **kwargs):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = LlavaLlamaModel(config)
        self.data_name = kwargs['data_name']
        self.k = kwargs['k']
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        dim = kwargs['dim']
        self.dim = dim
        false_dim_override = kwargs.pop('false_dim_override', None)
        myfc1_in_override = kwargs.pop('myfc1_in_override', None)
        g_dim_override = kwargs.pop('g_dim_override', None)
        g_out_override = kwargs.pop('g_out_override', None)
        if self.data_name == 'harm_c':
            self.false_dim = 128
            self.g_dim = 128
            self.g_out = 128
        elif self.data_name == 'harm_p':
            self.false_dim = 1024
            self.g_dim = 512
            self.g_out = 512
        elif self.data_name == 'harm_pc':
            self.false_dim = 1024
            self.g_dim = 512
            self.g_out = 256
        elif self.data_name == 'fhm':
            self.false_dim = 64
            self.g_dim = 256
            self.g_out = 256
        elif self.data_name == 'recovery':
            self.false_dim = 128
            self.g_dim = 128
            self.g_out = 128
        elif self.data_name == 'gossipcop':
            self.false_dim = 256
            self.g_dim = 256
            self.g_out = 256
        if false_dim_override is not None:
            self.false_dim = false_dim_override
        if g_dim_override is not None:
            self.g_dim = g_dim_override
        if g_out_override is not None:
            self.g_out = g_out_override
        myfc1_in = myfc1_in_override if myfc1_in_override is not None else dim + self.false_dim + self.g_out
        self.myfc1 = nn.Linear(myfc1_in, dim)
        self.drop = nn.Dropout(p=kwargs['drop1'])
        self.drop2 = nn.Dropout(p=kwargs['drop2'])
        self.drop3 = nn.Dropout(p=0.0)
        self.predict = nn.Linear(dim, 1)
        self.ocr_text_map = nn.Linear(config.hidden_size, self.false_dim)
        self.ocr_token_map = nn.Linear(config.hidden_size, self.false_dim)
        self.image_map = nn.Linear(config.hidden_size, self.false_dim)
        self.hateful_map = nn.Linear(config.hidden_size, dim)
        self.ocr_othering_map = nn.Linear(self.false_dim + 64, self.false_dim)
        self.bce = BCEWithLogitsLoss(reduction='mean')
        self.cross_entropy = CrossEntropyLoss()
        self.post_init()
        nn.init.xavier_uniform_(self.myfc1.weight)
        nn.init.zeros_(self.myfc1.bias)
        nn.init.xavier_uniform_(self.predict.weight)
        nn.init.zeros_(self.predict.bias)
        nn.init.xavier_uniform_(self.ocr_text_map.weight)
        nn.init.zeros_(self.ocr_text_map.bias)
        nn.init.xavier_uniform_(self.image_map.weight)
        nn.init.zeros_(self.image_map.bias)
        nn.init.xavier_uniform_(self.hateful_map.weight)
        nn.init.zeros_(self.hateful_map.bias)

    def get_model(self):
        return self.model

    def build_GCN(self):
        if self.data_name == 'harm_p' or self.data_name == 'gossipcop' or self.data_name == 'harm_pc':
            self.conv1 = GCNConv(self.false_dim, self.g_dim).to(dtype=self.dtype)
        else:
            self.conv1 = GCNConv(self.false_dim, self.g_dim).to(dtype=self.dtype)
        self.conv_linear = nn.Linear(self.g_dim, self.g_out).to(dtype=self.dtype)

    def forward(self, input_ids: torch.LongTensor=None, attention_mask: Optional[torch.Tensor]=None, position_ids: Optional[torch.LongTensor]=None, past_key_values: Optional[List[torch.FloatTensor]]=None, inputs_embeds: Optional[torch.FloatTensor]=None, labels: Optional[torch.LongTensor]=None, use_cache: Optional[bool]=None, output_attentions: Optional[bool]=True, output_hidden_states: Optional[bool]=None, images: Optional[torch.FloatTensor]=None, image_sizes: Optional[List[List[int]]]=None, return_dict: Optional[bool]=None, ocr_text_input_ids: torch.LongTensor=None, ocr_text_attention_mask: Optional[torch.Tensor]=None, ocr_embs: Optional[torch.Tensor]=None, token_embs=None, patch_edges_s=None, patch_edges_e=None) -> Union[Tuple, CausalLMOutputWithPast]:
        if inputs_embeds is None:
            seq_lens, position_ids, attention_mask, past_key_values, inputs_embeds, image_features, image_projected, image_indics = self.prepare_inputs_for_multimodal(input_ids, position_ids, attention_mask, past_key_values, images, image_sizes)
            outputs = self.get_model()(input_ids=None, attention_mask=None, position_ids=position_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache, output_attentions=True, output_hidden_states=False, return_dict=return_dict)
            batch_size = inputs_embeds.shape[0]
            attentions = outputs.attentions[-1]
            hidden = outputs.last_hidden_state
            hidden_states = self.hateful_map(hidden)
            data_list = []
            mean_text_embs = []
            token_embs = self.ocr_token_map(token_embs.to(dtype=self.dtype))
            image_embs = self.image_map(image_features)
            cls_image_features = image_embs[:, 0]
            for i in range(batch_size):
                image_start = image_indics[i]
                image_end = image_start + 577
                token_start = image_end + 2
                # Cached tokens can be shorter than the tokenizer output.
                # Preserve batch padding, but never index past available nodes.
                token_len = min(int(ocr_text_attention_mask[i].sum()) - 1,
                                token_embs.shape[1], attentions.shape[-2] - token_start)
                token_end = token_start + token_len
                choice_image = [j for j in range(image_start, image_end)]
                choice_token_attn = [l for l in range(token_start, token_end)]
                choice_token = [l for l in range(token_start, token_end)]
                num_token = len(choice_token)
                num_patch = len(choice_image)
                mean_text_embs.append(torch.mean(token_embs[i], dim=0))
                attn = attentions[i][:, choice_token_attn][:, :, choice_image]
                cosine_sims = torch.sum(attn, dim=0)
                patch_emb = image_embs[i]
                token_emb = token_embs[i][:num_token]
                x = torch.cat([patch_emb, token_emb], dim=0)
                chosen_patches = torch.topk(cosine_sims, k=self.k).indices
                patch_indices = torch.cat([chosen_patches, torch.zeros((num_token, 1), dtype=torch.long).to(cosine_sims.device)], dim=1)
                patch_indices = patch_indices.flatten()
                token_indices = torch.arange(num_patch, num_patch + num_token).repeat_interleave(self.k + 1).to(patch_indices.device)
                token_seq_indices = torch.arange(num_patch + 1, num_patch + num_token).to(patch_indices.device)
                edge_s = torch.cat([token_indices, patch_indices, token_seq_indices, token_seq_indices - 1, patch_edges_s[0]])
                edge_e = torch.cat([patch_indices, token_indices, token_seq_indices - 1, token_seq_indices, patch_edges_e[0]])
                edge_index = torch.stack([edge_s, edge_e], dim=0)
                type_num = torch.tensor([[num_patch, num_token]], dtype=torch.long)
                data = Data(x=x, edge_index=edge_index, type_num=type_num)
                data_list.append(data)
            batch_graphs = Batch.from_data_list(data_list)
            x = self.conv1(batch_graphs.x.to(dtype=self.dtype), batch_graphs.edge_index)
            x = global_mean_pool(x, batch_graphs.batch)
            x = self.drop(x)
            x = self.conv_linear(x)
            hidden_states = hidden_states[torch.arange(batch_size), seq_lens]
            text_embs = torch.stack(mean_text_embs)
            false_hidden_states = torch.mul(text_embs, cls_image_features)
            parts = [hidden_states.to(self.dtype), false_hidden_states]
            extra = self.myfc1.in_features - (self.dim + self.false_dim + self.g_out)
            if extra:
                if ocr_embs is None or ocr_embs.shape[-1] != extra:
                    raise ValueError(f'Checkpoint requires {extra} cached feature dimensions')
                parts.append(ocr_embs.to(self.dtype))
            parts.append(x)
            myfc1_input = torch.cat(parts, dim=-1)
            hidden_states = self.drop(torch.relu(self.myfc1(myfc1_input)))
            logits = self.predict(hidden_states)
            total_loss = self.bce(logits.view(-1).float(), labels.view(-1).float()) if labels is not None else None
            preds = torch.sigmoid(logits)
        return {'loss': total_loss, 'logits': preds}
AutoConfig.register('llava_llama', LlavaConfig)
AutoModelForCausalLM.register(LlavaConfig, LlavaLlamaForCausalLM)
