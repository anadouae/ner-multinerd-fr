"""Controle minimal d'un texte envoye a l'API.

Le modele lit au plus 128 sous-mots par phrase. L'API refuse quand meme un
texte trop long, pour ne pas charger le serveur avec un collage enorme.
"""

LIMITE_CARACTERES = 4000

MESSAGE_VIDE = "Le texte est vide. Ecris une phrase, puis relance l'analyse."
MESSAGE_TROP_LONG = (
    f"Le texte est trop long. La limite est de {LIMITE_CARACTERES} caracteres."
)
MESSAGE_INATTENDU = (
    "Le texte contient des caracteres inattendus. "
    "Les caracteres de controle, hors tabulation et retour a la ligne, sont refuses."
)


def caracteres_inattendus(texte):
    """Vrai si le texte contient un caractere de controle interdit."""
    for car in texte:
        code = ord(car)
        if car in "\t\n\r":
            continue
        if code < 32 or code == 127:
            return True
    return False


def controler_texte(texte):
    """Rend (ok, message, vide). ok=False si l'entree doit etre refusee."""
    if texte is None:
        return False, MESSAGE_VIDE, True
    if not isinstance(texte, str):
        return False, "Le champ texte doit etre une chaine de caracteres.", False
    if not texte.strip():
        return False, MESSAGE_VIDE, True
    if len(texte) > LIMITE_CARACTERES:
        return False, MESSAGE_TROP_LONG, False
    if caracteres_inattendus(texte):
        return False, MESSAGE_INATTENDU, False
    return True, "", False
