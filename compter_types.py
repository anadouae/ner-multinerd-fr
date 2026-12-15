import json, collections, os

REVUE = "2814b78e7af4b5a1f1886fe7ad49632de4d9dd25"
BASE = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub",
                    "datasets--Babelscape--multinerd", "snapshots", REVUE)
TYPES = ["PER", "ORG", "LOC", "ANIM", "BIO", "CEL", "DIS", "EVE",
         "FOOD", "INST", "MEDIA", "MYTH", "PLANT", "TIME", "VEHI"]
NOMS = ["O"] + [p + t for t in TYPES for p in ("B-", "I-")]

for split, fichier in (("train", r"\train\train_fr.jsonl"), ("val", r"\val\val_fr.jsonl"),
                       ("test", r"\test\test_fr.jsonl")):
    c = collections.Counter()
    n = 0
    with open(BASE + fichier, encoding="utf-8") as f:
        for ligne in f:
            d = json.loads(ligne)
            n += 1
            for t in d["ner_tags"]:
                nom = NOMS[t]
                if nom.startswith("B-"):
                    c[nom[2:]] += 1
    total = sum(c.values())
    ordre = sorted(TYPES, key=lambda t: c[t])
    print("%s : %d phrases, %d entites" % (split, n, total))
    print("   " + " | ".join("%s %d" % (t, c[t]) for t in ordre))
