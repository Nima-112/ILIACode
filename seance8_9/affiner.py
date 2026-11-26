import json
import random
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MOTEUR, SORTIE = sys.argv[1], sys.argv[2]
#.from_pretrained katjib les fichiers mn local db
tokeniseur = AutoTokenizer.from_pretrained(MOTEUR)
moteur = AutoModelForCausalLM.from_pretrained(MOTEUR, torch_dtype=torch.bfloat16, device_map="cuda")
moteur.gradient_checkpointing_enable()#kayhbs l grad dyl les matrices Wv Wq .. w taykhli ghi lmatrice dyl input E, 
moteur.enable_input_require_grads()#katqolo matkhlish les grad mstokyin, mli anhtaj ana shi grad anhssbhum

moteur = get_peft_model(moteur, LoraConfig(r=16, target_modules=["q_proj", "v_proj","o_proj" , "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM", lora_alpha=32 ,lora_dropout=0.05)) #["q_proj", "v_proj"]:les matrices li ghayt adaptaw
entraines = [p for p in moteur.parameters() if p.requires_grad]#p sont des tenseurs des matrices li huma des a et b
for p in entraines:
    p.data = p.data.float() #p.data. pour acceder au valeurs numeriques de tenseurs
print("paramètres entraînés", sum(p.numel() for p in entraines))


def exemple(paire):
    demande = tokeniseur.apply_chat_template(
        [{"role": "user", "content": paire["demande"]}], tokenize=False, add_generation_prompt=True)#hadi yllh demande, hta nzid l reponse, w nn tokeniser kulshi f mrra, demande katsala hta ldak le mot assistant
    ids_demande = tokeniseur(demande)["input_ids"]#kan stokiwha tokenisee bash apres on applique le masque
    ids = tokeniseur(demande + paire["reponse"] + "<|im_end|>")["input_ids"]
    cibles = [-100] * len(ids_demande) + ids[len(ids_demande):]#les tokens kamlin demande htal assistant kanrj3uha -100, w les tokens li kaynin f reponse kanrj3iwha b token dyalha, bach l loss ytsawb ghir 3la tokens dyal reponse, hada hua lmasque
    return torch.tensor([ids]).cuda(), torch.tensor([cibles]).cuda()#output kan listes,anrduhum tenseur


paires = json.load(open("paires.json", encoding="utf-8"))
adam = torch.optim.AdamW(entraines, lr=2e-4)
random.seed(0)
for epoque in range(2):
    random.shuffle(paires)
    pertes = [] #entrainement stochastique, kanhssb loss par element mashi batch, bach n9dr n3awd ndir backpropagation w nupdate les poids dyal les matrices li ghayt adaptaw
    for paire in paires:
        ids, cibles = exemple(paire)
        perte = moteur(input_ids=ids, labels=cibles).loss #moteur ay3teni liste de proba pour chaque position, labels=cibles kat3ti l proba dyl true tokens pour la demande li katbda mn user, token = -100 y3ni maghaylqash w mayhsbsh loss, apres fash ysali demande w yduz l reponse, w aylqa raqm dyl token lhqiqi w yhssb loss cross entropy eadi
        perte.backward()#a new bnew
        adam.step()
        adam.zero_grad()#supprimer les grad
        pertes.append(perte.item())#pertes est defini dapres loss, cest un tenseur fih element wahd, dakshi bash tandir .item() bach n9dr nconvertiw l float, bach n9dr ndir sum w ndir division 3la len(pertes)
    print(f"époque {epoque + 1}, perte moyenne {sum(pertes) / len(pertes):.3f}") 

for p in entraines:
    p.data = p.data.to(torch.float16)
moteur.save_pretrained(SORTIE)# dossier SORTIE
print("adaptateur enregistré dans le dossier", SORTIE)
