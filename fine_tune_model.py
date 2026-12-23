import random
import os
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from project_utils import ModelConfig, set_grad_after_loRA, InstructorDataset_simplified_qwen3, collate_encoded_data_mask, \
    load_train_test_data, InstructorDataset
from functools import partial
from llm_simplify import model_simplify_v2
import json
from data_process_cwru import extract_data_from_txt_v1, txt_add_rag


os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
device = torch.device('cuda:1')

for train_speed in [1730, 1750, 1772, 1797]:
    for fold in [1, 2, 3, 4, 5]:
        config = ModelConfig(
            learning_rate=0.0001,
            train_rate=0.9,
            speed=train_speed,
            used_device=device,
            lora_r=4,
            lora_alpha=4,
            batch_size=4,
            num_epo=10,
            train_batch_shuffle=True
        )

        model_path = f"models--Qwen--Qwen3-0.6B"
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        qwen3 = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)

        pth_list = [
            f'data/train/{config.speed}/sf_txt_{config.speed}_train_f{fold}.jsonl'
        ]
        train_txt_list, test_txt_list = extract_data_from_txt_v1(pth_list)

        qwen3, tokenizer, old2new_dict, new2old_dict = model_simplify_v2(qwen3, tokenizer, f'data/train/{config.speed}/sf_txt_{config.speed}_train_f{fold}.jsonl')

        for params in qwen3.parameters():
            params.requires_grad = False
        target_modules_list = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
        saved_modules_list = ['embed_tokens', 'norm']
        lora_config = LoraConfig(task_type=TaskType.CAUSAL_LM,
                                 r=config.lora_r,
                                 lora_alpha=config.lora_alpha,
                                 target_modules=target_modules_list,
                                 # modules_to_save=saved_modules_list,
                                 inference_mode=False)
        new_model = get_peft_model(qwen3, lora_config)
        set_grad_after_loRA(new_model.named_parameters(), saved_modules_list)

        random.shuffle(train_txt_list)

        train_dataset = InstructorDataset_simplified_qwen3(train_txt_list, tokenizer, old2new_dict)
        simplified_collate_func = partial(collate_encoded_data_mask, pad_id=old2new_dict[str(151645)])

        train_loader = DataLoader(train_dataset, config.batch_size,
                                  shuffle=config.train_batch_shuffle,
                                  collate_fn=simplified_collate_func)
        test_loader = DataLoader(test_dataset, config.batch_size,
                                 shuffle=False,
                                 collate_fn=simplified_collate_func)

        new_model.to(config.used_device)
        optimizer = torch.optim.AdamW(new_model.parameters(), lr=config.learning_rate)
        loss_fuc = torch.nn.CrossEntropyLoss()
        num_epos = config.num_epo
        loss_in_train, cls_acc_in_train, gen_acc_in_train = [], [], []
        loss_train_best, token_gen_acc_best, inference_cls_acc_best = torch.inf, 0, 0

        with open(f'train_info_store/{config.speed}/train_test_epo_information_{config.speed}_f{fold}.txt', 'w') as file:
            for epo in range(num_epos):
                train_time_start = time.time()
                loss_epo_train = 0
                num_train_cls, num_train_all_tok = 0, 0
                for inputs, labels in tqdm(train_loader):
                    new_model.train()
                    inputs, labels = inputs.to(config.used_device), labels.to(config.used_device)
                    optimizer.zero_grad()
                    logits_p = new_model(inputs).logits
                    loss = loss_fuc(logits_p.flatten(0, 1), labels.flatten())
                    loss.backward()
                    optimizer.step()
                    loss_epo_train += loss.item()
                    pred_labels = torch.argmax(logits_p, dim=-1)
                    per_pred_label = torch.reshape(pred_labels, (inputs.shape[0], inputs.shape[1]))
                    for per_idx in range(inputs.shape[0]):
                        per_label = labels[per_idx]
                        mask = per_label != -100
                        per_pred = pred_labels[per_idx]
                        if torch.equal(per_pred[mask][-5:], per_label[mask][-5:]):
                            num_train_cls += 1
                        num_train_all_tok += (torch.sum(per_pred[mask] == per_label[mask])/len(per_pred[mask])*100)
                train_time_cost = time.time() - train_time_start
                loss_epo_train /= len(train_loader)
                loss_in_train.append(loss_epo_train)
                train_acc_cls = num_train_cls / len(train_dataset) * 100
                cls_acc_in_train.append(train_acc_cls)
                train_acc_gen = num_train_all_tok / len(train_dataset)
                gen_acc_in_train.append(train_acc_gen.item())
                if loss_epo_train < loss_train_best and train_acc_gen >= token_gen_acc_best and train_acc_cls >= inference_cls_acc_best:
                    loss_train_best = loss_epo_train
                    token_gen_acc_best = train_acc_gen
                    inference_cls_acc_best = train_acc_cls
                    torch.save(new_model.state_dict(), f'model_parm/{config.speed}/fd_llm_{config.speed}_f{fold}.pth')
                    print(f'=====Best Epoch is updated into {epo + 1}=====')
                print(f'Epoch:[{epo + 1}/{num_epos}] Time_Cost:{train_time_cost:.4f}s Total_Loss:{loss_epo_train:.4f} --Fold:{fold} ', end='')
                print(f'CLS_Acc:{train_acc_cls:.2f}%-[{num_train_cls}/{len(train_dataset)}] GEN_Acc:{train_acc_gen:.2f}% --Fold:{fold} ')
                file.write(f'Epoch:[{epo + 1}/{num_epos}] Time_Cost:{train_time_cost:.4f}s Total_Loss:{loss_epo_train}')
                file.write(f'CLS_Acc:{train_acc_cls:.2f}%-[{num_train_cls}/{len(train_dataset)}] GEN_Acc:{train_acc_gen:.2f}%\n')

