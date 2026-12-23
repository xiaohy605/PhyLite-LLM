import time
import torch
from torch import nn
from torch.utils.data import Dataset
import random
from tqdm import tqdm
import json
from scipy.io import loadmat


class ModelConfig(nn.Module):
    def __init__(self, learning_rate, train_rate, speed, used_device, lora_r, lora_alpha, batch_size, num_epo,
                 train_batch_shuffle):
        super(ModelConfig, self).__init__()
        self.learning_rate = learning_rate
        self.train_rate = train_rate
        self.speed = speed
        self.used_device = used_device
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.batch_size = batch_size
        self.num_epo = num_epo
        self.train_batch_shuffle = train_batch_shuffle


def set_grad_after_loRA(model_named_parameters, saved_modules_list, show_set_result=False):
    for name, par in model_named_parameters:
        for per_saved in saved_modules_list:
            if per_saved in name:
                par.requires_grad = True
                if show_set_result:
                    print(name, ' ', par.requires_grad)
                break


def check_every_grad_stat(model_named_parameters, show_each_stat=False):
    update_param, all_param = 0, 0
    for name, par in model_named_parameters:
        all_param += par.numel()
        if show_each_stat:
            print(name, f' Num:{par.numel()}', 'Grad_State', par.requires_grad)
        if par.requires_grad:
            update_param += par.numel()
    print(f'Trainable_num:{update_param} Total_num:{all_param} Trainable%:{100*update_param / all_param:.4f}')


class InstructorDataset(Dataset):
    def __init__(self, textset_list, tokenizer):
        self.encoded_datas = []
        for txt_idx in range(len(textset_list)):
            inputs_txt = tokenizer.apply_chat_template(
                [{"role": "user", "content": textset_list[txt_idx][0]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
            outputs_txt = textset_list[txt_idx][1]
            this_text = inputs_txt+outputs_txt
            self.encoded_datas.append([len(tokenizer.encode(inputs_txt))]+tokenizer.encode(this_text))

    def __getitem__(self, item):
        return self.encoded_datas[item]

    def __len__(self):
        return len(self.encoded_datas)

class InstructorDataset_simplified_qwen3(Dataset):
    def __init__(self, textset_list, tokenizer, old2new_dict):
        self.encoded_datas = []
        for txt_idx in range(len(textset_list)):
            inputs_txt = tokenizer.apply_chat_template(
                [{"role": "user", "content": textset_list[txt_idx][0].strip()}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
            outputs_txt = textset_list[txt_idx][1].strip()
            # this_text = inputs_txt+outputs_txt
            old_tokens = tokenizer.encode(inputs_txt) + tokenizer.encode(outputs_txt)
            new_tokens = [old2new_dict[str(old_id)] for old_id in old_tokens]
            self.encoded_datas.append([len(tokenizer.encode(inputs_txt))]+new_tokens)

    def __getitem__(self, item):
        return self.encoded_datas[item]

    def __len__(self):
        return len(self.encoded_datas)

def collate_encoded_data_mask(encoded_datas, pad_id=151645, ignore_idx=-100):
    max_batch_len = max(len(per_data[1:]) for per_data in encoded_datas)
    inputs_lst, targets_lst = [], []
    for per_data in encoded_datas:
        delta_len = max_batch_len - len(per_data[1:])
        ins_inp_len, true_data = per_data[0], per_data[1:]
        new_per_data = true_data.copy()
        new_per_data.extend([pad_id]*(delta_len+1))
        inputs, targets = torch.tensor(new_per_data[:-1]), torch.tensor(new_per_data[1:])
        mask_ids = torch.nonzero(targets == pad_id).squeeze()
        if len(mask_ids) > 3:
            targets[mask_ids[3:]] = ignore_idx
        targets[:ins_inp_len-1] = ignore_idx
        inputs_lst.append(inputs)
        targets_lst.append(targets)
    inputs_tensor, targets_lst = torch.stack(inputs_lst, dim=0), torch.stack(targets_lst, dim=0)
    return inputs_tensor, targets_lst


def collate_encoded_data_no_mask(encoded_datas, pad_id=151645, ignore_idx=-100):
    max_batch_len = max(len(per_data) for per_data in encoded_datas)
    inputs_lst, targets_lst = [], []
    for per_data in encoded_datas:
        delta_len = max_batch_len - len(per_data)
        new_per_data = per_data.copy()
        new_per_data.append([pad_id]*(delta_len+1))
        inputs, targets = torch.tensor(new_per_data[:-1]), torch.tensor(new_per_data[1:])
        mask_ids = torch.nonzero(targets == pad_id).squeeze()
        if len(mask_ids) > 1:
            targets[mask_ids[1:]] = ignore_idx
        inputs_lst.append(inputs)
        targets_lst.append(targets)
    inputs_tensor, targets_lst = torch.stack(inputs_lst, dim=0), torch.stack(targets_lst, dim=0)
    return inputs_tensor, targets_lst











