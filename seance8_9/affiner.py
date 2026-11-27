"""Affinage amélioré de la BASE Qwen2.5-Coder-7B (pas Instruct).

Usage : python affiner_base.py /modeles/Qwen2.5-Coder-7B /modeles/iliacode-base

Différences avec affiner.py :
 1. les lignes de <|im_start|> et <|im_end|> sont initialisées depuis <|endoftext|>
    (le seul token de fin que la base connaît) puis entraînées (trainable_token_indices) ;
 2. LoRA sur les 7 matrices de chaque couche, rang 16 ;
 3. 200 paires + paires_extra.json, 3 époques, lots de 8, warmup + cosinus ;
 4. le moteur est fusionné et enregistré en entier (vLLM ne sert pas les lignes
    d'embedding entraînées d'un adaptateur LoRA).
"""
import json
import math
import os
import random
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

MOTEUR, SORTIE = sys.argv[1], sys.argv[2]
EPOQUES, LOT, LR = 3, 8, 2e-4

tokeniseur = AutoTokenizer.from_pretrained(MOTEUR)
moteur = AutoModelForCausalLM.from_pretrained(MOTEUR, dtype=torch.bfloat16, device_map="cuda")
DEBUT, FIN, EOT = (tokeniseur.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"))

with torch.no_grad():  # 1. la fin de réponse hérite de la fin de fichier
    for table in (moteur.get_input_embeddings().weight, moteur.get_output_embeddings().weight):
        table[FIN] = table[EOT]
        table[DEBUT] = table[EOT]

moteur.gradient_checkpointing_enable()
moteur.enable_input_require_grads()
moteur = get_peft_model(moteur, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    trainable_token_indices={"embed_tokens": [DEBUT, FIN], "lm_head": [DEBUT, FIN]}))
entraines = [p for p in moteur.parameters() if p.requires_grad]
for p in entraines:
    p.data = p.data.float()
print("paramètres entraînés", sum(p.numel() for p in entraines))


def exemple(paire):
    demande = tokeniseur.apply_chat_template(
        [{"role": "user", "content": paire["demande"]}], tokenize=False, add_generation_prompt=True)
    ids_demande = tokeniseur(demande)["input_ids"]
    ids = tokeniseur(demande + paire["reponse"] + "<|im_end|>")["input_ids"]
    cibles = [-100] * len(ids_demande) + ids[len(ids_demande):]
    return torch.tensor([ids]).cuda(), torch.tensor([cibles]).cuda()


paires = json.load(open("paires.json", encoding="utf-8"))
if os.path.exists("paires_extra.json"):
    paires += json.load(open("paires_extra.json", encoding="utf-8"))
print("paires", len(paires))

adam = torch.optim.AdamW(entraines, lr=LR, weight_decay=0.0)
pas = EPOQUES * math.ceil(len(paires) / LOT)
plan = get_cosine_schedule_with_warmup(adam, int(0.05 * pas), pas)
random.seed(0)
for epoque in range(EPOQUES):
    random.shuffle(paires)
    pertes = []
    for k, paire in enumerate(paires):
        ids, cibles = exemple(paire)
        perte = moteur(input_ids=ids, labels=cibles).loss
        (perte / LOT).backward()
        pertes.append(perte.item())
        if (k + 1) % LOT == 0 or k + 1 == len(paires):
            torch.nn.utils.clip_grad_norm_(entraines, 1.0)
            adam.step()
            plan.step()
            adam.zero_grad()
    print(f"époque {epoque + 1}, perte moyenne {sum(pertes) / len(pertes):.3f}")

moteur = moteur.merge_and_unload().to(torch.bfloat16)
moteur.generation_config.eos_token_id = [FIN, EOT]
moteur.save_pretrained(SORTIE)
tokeniseur.save_pretrained(SORTIE)
print("moteur fusionné enregistré dans", SORTIE)