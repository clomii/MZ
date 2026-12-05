"""Pripraví zaslepené podklady alebo vyhodnotí k nim priradené posudky."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


GENRES = {
    "rozsirenie": {
        "pribeh": ("P1", "P4", "P5"),
        "vysvetlenie": ("P2", "P6", "P7"),
        "email": ("P3", "P8", "P9"),
    },
    "doplnenie": {
        "pribeh": ("P10", "P11", "P12", "P13"),
        "vysvetlenie": ("P14", "P15", "P16", "P17"),
        "email": ("P18", "P19", "P20", "P21"),
    },
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def audit_sample(data):
    index = {
        (row["prompt_id"], row["configuration"], row["settings"]["seed"]): row
        for row in data["generations"]
    }
    rng = random.Random(48317)
    sample = []
    for prompts in GENRES["rozsirenie"].values():
        modes = ["B", "T02", "T12", "P055", "P100"]
        rng.shuffle(modes)
        for prompt, indices in zip(prompts, ((0, 1, 2), (2, 3, 4), (4, 0, 1))):
            for index_mode, seed in zip(indices, rng.sample([17, 42, 123], 3)):
                for limit in (128, 512):
                    sample.append(index[prompt, f"{modes[index_mode]}_{limit}", seed])
    rng.shuffle(sample)
    return sample


def blind_cases(data, dataset):
    if dataset == "rozsirenie":
        rows = audit_sample(data)
        prefix = "A"
    else:
        rows = data["generations"].copy()
        random.Random(702341).shuffle(rows)
        prefix = "D"
    return {f"{prefix}{i:02}": row for i, row in enumerate(rows, start=1)}


def metrics(rows):
    scores = [row["posudok"] for row in rows]
    fields = ("jadro", "forma", "priklad", "splnene", "pouzitelny")
    return {
        "n": len(rows),
        "ukoncene_limitom": sum(row["stop_type"] == "limit" for row in rows),
        "priemer_tokenov": round(mean(row["tokeny"] for row in rows), 2),
        **{
            field: sum(score[field] for score in scores if field in score)
            for field in fields
            if any(field in score for score in scores)
        },
    }


def evaluate(cases, review, dataset):
    scores = review["posudky"]
    if set(scores) != set(cases):
        raise ValueError("Anonymné kódy posudkov sa musia zhodovať s podkladmi.")

    genre_by_prompt = {
        prompt: genre for genre, prompts in GENRES[dataset].items() for prompt in prompts
    }
    outputs = []
    for blinded_id, generation in cases.items():
        prompt = generation["prompt_id"]
        genre = genre_by_prompt[prompt]
        score = scores[blinded_id].copy()
        fields = ["jadro", "splnene" if dataset == "rozsirenie" else "forma"]
        if dataset == "doplnenie" and genre == "vysvetlenie":
            fields.append("priklad")
        if genre == "email":
            fields.append("pouzitelny")
        if set(score) != {*fields, "poznamka"} or any(score[k] not in (0, 1) for k in fields):
            raise ValueError(f"{blinded_id}: neplatné položky posudku.")
        if not isinstance(score["poznamka"], str) or not score["poznamka"].strip():
            raise ValueError(f"{blinded_id}: chýba zdôvodnenie.")
        if dataset == "doplnenie":
            score["splnene"] = int(score["jadro"] and score["forma"] and score.get("priklad", 1))
        if score["splnene"] > score["jadro"] or score.get("pouzitelny", 0) > score["splnene"]:
            raise ValueError(f"{blinded_id}: posudok má nezlučiteľné položky.")
        outputs.append({
            "anonymny_id": blinded_id,
            "id": generation["id"],
            "prompt": prompt,
            "zaner": genre,
            "konfiguracia": generation["configuration"],
            "seed": generation["settings"]["seed"],
            "limit": generation["settings"]["n_predict"],
            "tokeny": generation["tokens_predicted"],
            "stop_type": generation["stop_type"],
            "posudok": score,
        })

    groups = {name: defaultdict(list) for name in ("zaner_a_limit", "konfiguracia", "prompt_a_konfiguracia")}
    for row in outputs:
        groups["zaner_a_limit"][f"{row['zaner']}_{row['limit']}"].append(row)
        groups["konfiguracia"][row["konfiguracia"]].append(row)
        groups["prompt_a_konfiguracia"][f"{row['prompt']}_{row['konfiguracia']}"].append(row)

    return {
        "hodnotitel": review["hodnotitel"],
        "pocet": len(outputs),
        **{name: {key: metrics(rows) for key, rows in sorted(group.items())} for name, group in groups.items()},
        "vystupy": outputs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sada", required=True, choices=GENRES)
    parser.add_argument("--generovania", type=Path, required=True)
    parser.add_argument("--posudky", type=Path, help="Ak sa vynechá, vytvoria sa zaslepené podklady.")
    parser.add_argument("--vystup", type=Path, required=True)
    args = parser.parse_args()

    data = load_json(args.generovania)
    cases = blind_cases(data, args.sada)
    if args.posudky is None:
        result = [
            {"id": code, "prompt": data["prompts"][row["prompt_id"]], "odpoved": row["text"]}
            for code, row in cases.items()
        ]
    else:
        result = evaluate(cases, load_json(args.posudky), args.sada)
    save_json(args.vystup, result)


if __name__ == "__main__":
    main()
