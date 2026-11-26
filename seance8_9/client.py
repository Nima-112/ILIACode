import json
import os
import re
import urllib.request
from pathlib import Path

ADRESSE = "http://127.0.0.1:8000"
FIN = 151645
LEXIQUE = set(Path(__file__).with_name("lexique.txt").read_text(encoding="utf-8").split())


def lire_reglages(chemin="../seance7/reglages.json"):
    with open(chemin, encoding="utf-8") as fichier:
        return json.load(fichier)


def plier(mot):
    return mot


def canonicaliser(texte):
    return texte

#n max hia nbre max dyl tokens de la reponse generee par le modele, c'est a dire la taille max de la reponse
def demander(texte, type_demande, modele="moteur", n_max=400):
    reglage = lire_reglages()[type_demande]
    corps = {"model": modele,
            "messages": [{"role": "user", "content": canonicaliser(texte)}],
            "max_tokens": n_max,
            "temperature": reglage["temperature"],
            "top_p": reglage["p_noyau"],
            "seed": 0,
            "stop_token_ids": [FIN]} #kaatqolo fash dir akhir token ktbtih zid fin, ila nta qrerti twqf, sinon ila tsala nbr max d tokens, on va voir apres
    requete = urllib.request.Request(
        ADRESSE + "/v1/chat/completions", data=json.dumps(corps).encode("utf-8"), #smia dyl api "/v1/chat/completions" dyl open AI , tariqa bash jaya l formulaire dyal l requete, data=json.dumps(corps).encode("utf-8") hia bash nconvertiw corps li hia dictionnaire l json, w encode("utf-8") hia bash nconvertiw l json l bytes , kansifto texte sous format de formulaire mashi texte brute, bash hua yjawbk bnfs taeriqqa li swltih biha
        #nta katteh l role w content hia li kaynin f l json li kayrj3 l api, finish_reason hia li kat9ol lina wach jawb dyal l model tsala b stop token wla b max tokens
        headers={"Content-Type": "application/json",
                "Authorization": "Bearer " + os.environ["CLE_ILIACODE"]}) #kayna f var denvironment, hia li kat9ol lina wach 3ndna l autorisation bach nst3mlo l api, kayn f l environnement variable dyal systeme
    with urllib.request.urlopen(requete, timeout=300) as reponse:# 300 hia l timeout, ila ma jawbch l api f 300 sec, kaydir exception, kanshuf l requete wash wslat l serveur wla la, kansifto l requete w kanstna jawb, ila jawbna kayn f reponse.read(), kansiftih l json.loads bach nconvertiw l json l dictionnaire, kansiftih l ["choices"][0] bach nchofo l choix li jawbna bih, kansiftih l ["message"]["content"] bach nchofo l contenu dyal jawb, kansiftih l ["finish_reason"] bach nchofo wach jawb tsala b stop token wla b max tokens
        choix = json.loads(reponse.read())["choices"][0]
    return choix["message"]["content"], choix["finish_reason"] == "stop"
#"prompt" = texte li katb3tih l model, "max_tokens" = n max d tokens li model y9dr yjawb bih, "temperature" = parametre li kaydir randomness f l jawb, "top_p" = parametre li kaydir randomness f l jawb, "seed" = param
#false = ila jawb tsala b max tokens, true = ila jawb tsala b stop token