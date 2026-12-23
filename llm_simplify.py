from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from torch import nn
import json
from tqdm import tqdm


def model_simplify_v2(qwen3, tokenizer, data_path, show_model_struct=False):
    target_txt = []
    vocab_weights = qwen3.model.embed_tokens.weight.clone()
    add_fea_list = []
    for idx, item in enumerate(target_txt):
        chunk_list = tokenizer.encode(item)
        chunk_features = vocab_weights[chunk_list]
        added_features = torch.mean(chunk_features, dim=0)
        add_fea_list.append(added_features)

    _ = tokenizer.add_tokens(target_txt)
    qwen3.resize_token_embeddings(len(tokenizer))
    vocab_weights = qwen3.model.embed_tokens.weight.clone()
    for idx, item in enumerate(target_txt):
        encode_id = tokenizer.encode(item)
        vocab_weights[encode_id] = add_fea_list[idx]
    new_embeded_tokens = nn.Embedding(vocab_weights.shape[0], vocab_weights.shape[1])
    new_embeded_tokens.weight = nn.Parameter(vocab_weights)
    qwen3.model.embed_tokens = new_embeded_tokens
    new_lm_head = nn.Linear(vocab_weights.shape[1], vocab_weights.shape[0], bias=False)
    new_lm_head.weight = new_embeded_tokens.weight
    qwen3.lm_head = new_lm_head
    data_lists = []
    with open(data_path, 'r', encoding='utf-8') as data_file:
        input_list, output_list = [], []
        for line in data_file:
            assert line.strip(), 'none line'
            per_dict = json.loads(line.strip())
            input_list.append(per_dict['input'])
            output_list.append(per_dict['output'])
        for data_idx in tqdm(range(len(input_list))):
            token_inputs = tokenizer.encode(tokenizer.apply_chat_template(
                [{"role": "user", "content": input_list[data_idx].strip()}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            ))
            token_outputs = tokenizer.encode(output_list[data_idx].strip())
            data_lists.extend(token_inputs)
            data_lists.extend(token_outputs)
            # print(data_idx+1, '\n', token_inputs, '\n', token_outputs)
    data_file.close()
    data_lists.extend([151645])
    data_lists.extend(tokenizer.encode('参考样本'))
    data_lists.extend(tokenizer.encode('参考分析'))
    data_lists.extend(tokenizer.encode('当前样本'))
    final_lists = sorted(list(set(data_lists)))
    old2new_dict, new2old_dict = {}, {}
    for final_lists_idx in range(len(final_lists)):
        old2new_dict[str(final_lists[final_lists_idx])] = final_lists_idx
        new2old_dict[str(final_lists_idx)] = final_lists[final_lists_idx]
    vocab_weights = qwen3.model.embed_tokens.weight.clone()
    new_embeded_tokens = nn.Embedding(len(final_lists), vocab_weights.shape[1])
    new_embeded_tokens.weight = nn.Parameter(vocab_weights[final_lists])
    qwen3.model.embed_tokens = new_embeded_tokens
    new_lm_head = nn.Linear(vocab_weights.shape[1], len(final_lists), bias=False)
    new_lm_head.weight = new_embeded_tokens.weight
    qwen3.lm_head = new_lm_head
    if show_model_struct:
        print(qwen3)
    return qwen3, tokenizer, old2new_dict, new2old_dict


