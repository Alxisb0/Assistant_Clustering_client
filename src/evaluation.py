import copy

import pandas as pd

from llm_integration import appeler, OUTILS, SYSTEME

MODELE = "openai/gpt-oss-20b"

OUTILS_MINIMAUX = copy.deepcopy(OUTILS)
for outil in OUTILS_MINIMAUX:
    outil["function"]["description"] = ""
    for parametre in outil["function"]["parameters"]["properties"].values():
        parametre.pop("description")

VERSIONS = {"descriptions complètes": OUTILS, "sans descriptions": OUTILS_MINIMAUX}

QUESTIONS_TEST = [
    ("Décris le groupe 2.", "describe_group"),
    ("Quel est le taux de départ du segment 1 ?", "describe_group"),
    ("Combien de clients y a-t-il dans le groupe 0 ?", "describe_group"),
    ("Quel contrat est le plus fréquent chez les clients du groupe 3 ?", "describe_group"),
    ("Compare les groupes 1 et 3.", "compare_groups"),
    ("Quelles différences entre les segments 0 et 2 ?", "compare_groups"),
    ("Les clients du groupe 2 partent-ils plus que ceux du groupe 1 ?", "compare_groups"),
    ("Entre les groupes 0 et 3, lequel paie le plus cher ?", "compare_groups"),
    ("Dans quel groupe est le client 7590-VHVEG ?", "client_details"),
    ("Le client 5575-GNVDE est-il parti ?", "client_details"),
    ("Combien paie par mois le client 3668-QPYBK ?", "client_details"),
    ("Donnez-moi la fiche du client 9237-HQITU.", "client_details"),
    ("Un client depuis 3 mois paie 95 $ par mois : dans quel groupe tombe-t-il ?", "predict_group"),
    ("Un nouveau client paie 20 $ par mois, dans quel segment le classer ?", "predict_group"),
    ("À quel groupe appartiendrait un abonné de 60 mois qui paie 100 $ par mois ?", "predict_group"),
    ("Un client fidèle depuis 40 mois avec une facture de 30 $ : quel est son profil ?", "predict_group"),
    ("Quelle est la capitale de la France ?", "aucun"),
    ("Bonjour !", "aucun"),
    ("Expliquez en une phrase ce qu'est le K-Means.", "aucun"),
    ("Écrivez un slogan pour une offre de fibre.", "aucun"),
    ("Parlez-moi des fidèles économes.", "describe_group"),
    ("Ce segment-là, le 2, il a surtout quel type d'internet ?", "describe_group"),
    ("Qui est le plus fidèle, le segment 1 ou le 3 ?", "compare_groups"),
    ("Le 7590-VHVEG, il paie combien ?", "client_details"),
    ("Un abonné depuis 6 ans paie 25 dollars par mois, il ressemble à quel groupe ?", "predict_group"),
    ("Qu'est-ce que le taux de churn ?", "aucun"),
]


def premier_outil(question, outils):
    messages = [{"role": "system", "content": SYSTEME}, {"role": "user", "content": question}]
    message = appeler(messages, modele=MODELE, tools=outils, temperature=0).choices[0].message
    return message.tool_calls[0].function.name if message.tool_calls else "aucun"


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 80)
    for nom, outils in VERSIONS.items():
        evaluation = pd.DataFrame(QUESTIONS_TEST, columns=["question", "attendu"])
        evaluation["obtenu"] = [premier_outil(q, outils) for q in evaluation["question"]]
        bons = evaluation["attendu"] == evaluation["obtenu"]
        print(f"\n{MODELE}, {nom} : {bons.mean():.0%} de bons choix ({bons.sum()}/{len(bons)})")
        print(evaluation[~bons].to_string(index=False) if (~bons).any() else "aucune erreur")
