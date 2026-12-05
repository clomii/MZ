"""Párované rozšírenie experimentu: 9 promptov × 5 samplerov × 2 limity × 3 seedy."""
import argparse
from pathlib import Path

import experiment as core

EXTRA = {
    "P4": "Napíš po slovensky krátky príbeh v 5 až 7 vetách, bez nadpisu. Zuzana v čakárni na vlak nájde zelený kufor. Vysvetli, komu kufor patrí, a zakonči dej prekvapivým, ale logickým odhalením. Slová vlak a kufor použi aspoň raz, môžu byť skloňované.",
    "P5": "Napíš po slovensky krátky príbeh v 5 až 7 vetách, bez nadpisu. Martin na povale objaví starú mapu. Vysvetli, kam mapa vedie, a zakonči dej prekvapivým, ale logickým odhalením. Slová povala a mapa použi aspoň raz, môžu byť skloňované.",
    "P6": "V jednom krátkom odseku vysvetli po slovensky žiakovi základnej školy, prečo má kovová lyžička na dotyk chladnejší povrch než drevená, hoci boli obe v tej istej miestnosti. Spomeň teplotu oboch lyžičiek pred dotykom, smer prenosu tepla a porovnaj ich tepelnú vodivosť. Pridaj podobný príklad.",
    "P7": "V jednom krátkom odseku vysvetli po slovensky žiakovi základnej školy, prečo vidí blesk skôr, než počuje hrom. Vysvetli, ako navzájom súvisia svetlo, zvuk a ich rýchlosti. Pridaj podobný príklad z bežného života.",
    "P8": "Napíš po slovensky krátky formálny e-mail správcovi internátu. Požiadaj o zmenu termínu prevzatia kľúčov zo 6. februára na 9. februára pre meškanie vlaku. Uveď predmet, oslovenie, prosbu a poďakovanie. Podpíš sa menom Nina Kováčová.",
    "P9": "Napíš po slovensky krátky formálny e-mail koordinátorovi. Požiadaj o zmenu termínu pracovnej porady z 12. marca na 15. marca pre poruchu auta. Uveď predmet, oslovenie, prosbu a poďakovanie. Podpíš sa menom Daniel Horváth."
}

def configure():
    core.PROMPTS = {**core.PROMPTS, **EXTRA}
    core.CONFIGURATIONS = {
        f"{name}_{limit}": (*core.CONFIGURATIONS[name][:2], limit)
        for limit in (128, 512)
        for name in ("B", "T02", "T12", "P055", "P100")
    }
    core.ORDER_SEED = 20261203

if __name__ == "__main__":
    configure()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("generuj", help="spustí 270 generovaní")
    run.add_argument("--server", type=Path, required=True)
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--output", type=Path, default=Path("vysledky_rozsirenie"))
    run.add_argument("--gpu-layers", type=int, default=0)
    core.generate(parser.parse_args())
