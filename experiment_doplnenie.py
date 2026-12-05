"""Spustí párový test B a T12 na dvanástich nových slovenských promptoch."""

import argparse
from pathlib import Path

import experiment as core


PROMPTS = {
    "P10": (
        "Napíš po slovensky príbeh v 5 až 7 vetách, bez nadpisu. Hana nájde v hvezdárni "
        "starý budík, ktorý zazvoní v neobvyklom čase. Vysvetli, prečo zazvonil práve vtedy "
        "a kto ho tam nechal. Zakonči príbeh prekvapivým, ale logickým odhalením."
    ),
    "P11": (
        "Napíš po slovensky príbeh v 5 až 7 vetách, bez nadpisu. Michal v prázdnej telocvični "
        "nájde kriedovú šípku smerujúcu k zamknutému skladu. Vysvetli, kto ju nakreslil "
        "a na čo mala upozorniť. Zakonči príbeh prekvapivým, ale logickým odhalením."
    ),
    "P12": (
        "Napíš po slovensky príbeh v 5 až 7 vetách, bez nadpisu. Soňa nájde na brehu rieky "
        "rybársky plavák priviazaný o strom namiesto udice. Vysvetli, kto plavák priviazal "
        "a na čo slúžil. Zakonči príbeh prekvapivým, ale logickým odhalením."
    ),
    "P13": (
        "Napíš po slovensky príbeh v 5 až 7 vetách, bez nadpisu. Pred otvorením pekárne "
        "nájde Adam múkou zamazaný lístok s tromi číslami. Vysvetli, od koho je lístok "
        "a čo čísla znamenajú. Zakonči príbeh prekvapivým, ale logickým odhalením."
    ),
    "P14": (
        "V jednom krátkom odseku, najviac v piatich vetách, vysvetli po slovensky žiakovi "
        "základnej školy, prečo kocka ľadu pláva na vode. Porovnaj hustotu ľadu a kvapalnej "
        "vody a vysvetli, čo sa pri zamrznutí stane s objemom tej istej hmotnosti vody. "
        "Pridaj podobný príklad."
    ),
    "P15": (
        "V jednom krátkom odseku, najviac v piatich vetách, vysvetli po slovensky žiakovi "
        "základnej školy, prečo je vonku tieň toho istého stojaceho predmetu ráno dlhší "
        "než okolo slnečného poludnia. Spoj dĺžku tieňa s výškou Slnka nad obzorom "
        "a s uhlom dopadu svetla. Pridaj príklad, ako si to môže sám všimnúť."
    ),
    "P16": (
        "V jednom krátkom odseku, najviac v piatich vetách, vysvetli po slovensky žiakovi "
        "základnej školy, prečo v horách niekedy počujeme ozvenu. Spomeň odraz zvuku "
        "a vysvetli, prečo ozvena príde neskôr ako pôvodný zvuk. Pridaj podobný príklad."
    ),
    "P17": (
        "V jednom krátkom odseku, najviac v piatich vetách, vysvetli po slovensky žiakovi "
        "základnej školy, prečo v pokojnom vzduchu pristane pokrčená papierová guľa skôr "
        "ako rovnaký rozložený list. Porovnaj hmotnosť, vplyv gravitácie a odpor vzduchu. "
        "Pridaj podobný príklad."
    ),
    "P18": (
        "Napíš po slovensky krátky formálny e-mail knihovníčke. Požiadaj o posun termínu "
        "vrátenia knihy z 5. apríla na 8. apríla pre nečakaný pracovný výjazd. Uveď "
        "predmet, oslovenie, prosbu a poďakovanie. Podpíš sa menom Eva Benková."
    ),
    "P19": (
        "Napíš po slovensky krátky formálny e-mail trénerovi. Požiadaj o presunutie "
        "individuálneho tréningu zo 14. mája na 16. mája, lebo pôvodný termín koliduje "
        "s lekárskou prehliadkou. Uveď predmet, oslovenie, prosbu a poďakovanie. "
        "Podpíš sa menom Samuel Urban."
    ),
    "P20": (
        "Napíš po slovensky krátky formálny e-mail pracovníčke študijného oddelenia. "
        "Požiadaj o posun termínu odovzdania formulára cez školský portál z 3. októbra "
        "na 7. októbra pre výpadok internetového pripojenia. Uveď predmet, oslovenie, "
        "prosbu a poďakovanie. Podpíš sa menom Lucia Vargová."
    ),
    "P21": (
        "Napíš po slovensky krátky formálny e-mail správcovi komunitného centra. "
        "Požiadaj o presun rezervácie miestnosti z 21. júna na 24. júna pre preložený "
        "povinný seminár. Uveď predmet, oslovenie, prosbu a poďakovanie. "
        "Podpíš sa menom Martin Šimko."
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("vysledky_doplnenie"))
    parser.add_argument("--gpu-layers", type=int, default=0)
    args = parser.parse_args()

    core.PROMPTS = PROMPTS
    core.CONFIGURATIONS = {
        f"{mode}_{limit}": (*core.CONFIGURATIONS[mode][:2], limit)
        for limit in (128, 512)
        for mode in ("B", "T12")
    }
    core.SEEDS = (17, 42)
    core.ORDER_SEED = 604817
    core.generate(args)


if __name__ == "__main__":
    main()
