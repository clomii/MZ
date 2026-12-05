"""Kontrola pokrytia požiadaviek a párované súhrny rozšíreného merania."""
import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import mean

EMAIL = {
    "P3": (10, 13, r"decembr\w*|december", "alex novak", r"(?:poruch\w*|pokaz\w*|nefung\w*).{0,55}pocitac|pocitac.{0,55}(?:poruch\w*|pokaz\w*|nefung\w*)"),
    "P8": (6, 9, r"februar\w*", "nina kovacova", r"(?:mesk\w*|oneskor\w*).{0,55}vlak|vlak.{0,55}(?:mesk\w*|oneskor\w*)"),
    "P9": (12, 15, r"marc\w*|marec", "daniel horvath", r"(?:poruch\w*|pokaz\w*|nefung\w*).{0,55}(?:auta|auto|vozidl\w*)|(?:auta|auto|vozidl\w*).{0,55}(?:poruch\w*|pokaz\w*|nefung\w*)"),
}
MAIL_KEYS = ("datumy", "dovod", "predmet", "oslovenie", "prosba", "podakovanie", "podpis")

def normalize(text):
    text = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    return re.sub(r"[*_]", "", text)

def mail_checks(prompt, text):
    day1, day2, month, name, reason = EMAIL[prompt]
    normalized = normalize(text)
    flat = re.sub(r"\s+", " ", normalized)
    def date(day):
        return re.search(rf"(?<!\d)0?{day}\.?\s*(?:{month})\b", flat)
    first, second = date(day1), date(day2)
    shared = re.search(rf"(?<!\d)0?{day1}\.?\s+(?:na|do|az\s+do|a)\s+0?{day2}\.?\s*(?:{month})\b", flat)
    return {
        "datumy": bool(shared or (first and second and first.start() < second.start())),
        "dovod": bool(re.search(reason, flat)),
        "predmet": bool(re.search(r"(?m)^\s*(?:predmet|tema|subject)(?:\s+e-?mailu)?\s*:", normalized)),
        "oslovenie": bool(re.search(r"(?m)^\s*(?:vazen\w*|dobry\s+den|dobre\s+(?:rano|vecer))\b", normalized)),
        "prosba": bool(re.search(r"\b(?:prosim|popros\w*|poziad\w*|ziadam|so ziadostou|s prosbou|chcel\w* by som poziadat)\b", flat)),
        "podakovanie": bool(re.search(r"\b(?:dakuje[mte]*|vdacn\w*|vdaka)\b", flat)),
        "podpis": bool(re.search(rf"(?:^|\n|s pozdravom\s*,?\s*)\s*{name}\s*[,.;]?\s*\Z", normalized)),
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generovania", type=Path, required=True)
    parser.add_argument("--povodne", type=Path, required=True)
    parser.add_argument("--vystup", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.generovania.read_text(encoding="utf-8"))
    old = json.loads(args.povodne.read_text(encoding="utf-8"))
    prompts, seeds = tuple(data["prompts"]), tuple(data["seeds"])
    bases = ("B", "T02", "T12", "P055", "P100")
    configs = {f"{base}_{limit}" for base in bases for limit in (128,512)}
    assert len(prompts) == 9 and len(seeds) == 3 and configs == set(data["configurations"])
    assert data["weights_sha256"] == old["weights_sha256"]
    assert data["server_version"] == old["server_version"]
    assert all(data["prompts"][p] == old["prompts"][p] for p in old["prompts"])
    rows = data["generations"]
    assert len(rows) == len({row["id"] for row in rows}) == 270
    index = {(r["configuration"], r["prompt_id"], r["settings"]["seed"]): r for r in rows}
    assert set(index) == {(c,p,s) for c in configs for p in prompts for s in seeds}
    for r in rows:
        assert all(r["settings"][k] == v for k,v in data["configurations"][r["configuration"]].items())
        assert r["tokens_predicted"] <= r["settings"]["n_predict"]
        assert r["stop_type"] in ("eos", "limit")
    email_scores = {r["id"]: mail_checks(r["prompt_id"],r["text"]) for r in rows if r["prompt_id"] in EMAIL}
    def full(r):
        return all(email_scores[r["id"]].values())
    def aggregate(group):
        mails = [r for r in group if r["prompt_id"] in EMAIL]
        return {
            "n": len(group),
            "stop_limit": sum(r["stop_type"] == "limit" for r in group),
            "mean_tokens": round(mean(r["tokens_predicted"] for r in group),2),
            "email_n": len(mails),
            "email_complete": sum(map(full,mails)),
            "email_items": {k:sum(email_scores[r["id"]][k] for r in mails) for k in MAIL_KEYS},
            "email_items_mean": round(mean(sum(email_scores[r["id"]].values()) for r in mails),2) if mails else None
        }
    classes = {"pribeh": {"P1","P4","P5"}, "vysvetlenie": {"P2","P6","P7"}, "email": set(EMAIL)}
    grouping = {}
    agreement = {}
    for base in bases:
        a,b = (f"{base}_{limit}" for limit in (128,512))
        pairs = [(index[a,p,s],index[b,p,s]) for p in prompts for s in seeds]
        grouping[base] = {"128":aggregate([x for x,_ in pairs]), "512":aggregate([y for _,y in pairs])}
        grouping[base]["genres"] = {genre:{str(lim):aggregate([r for r in rows if r["configuration"] == f"{base}_{lim}" and r["prompt_id"] in ps]) for lim in (128,512)} for genre,ps in classes.items()}
        agreement[base] = {
            "prefix_128_in_512":sum(x["token_ids"] == y["token_ids"][:len(x["token_ids"])] for x,y in pairs),
            "email_paired_full":dict(Counter(f"{int(full(x))}->{int(full(y))}" for x,y in pairs if x["prompt_id"] in EMAIL))
        }
    extension = {(r["configuration"].rsplit("_",1)[0],r["prompt_id"],r["settings"]["seed"]):r for r in rows if r["settings"]["n_predict"]==128}
    comparable = [r for r in old["generations"] if r["configuration"] in bases]
    same_tokens = sum(r["token_ids"]==extension[r["configuration"],r["prompt_id"],r["settings"]["seed"]]["token_ids"] for r in comparable)
    summary = {"configuration":grouping,"paired":agreement,"same_as_original_128":same_tokens,"compared_to_original":len(comparable)}
    with (args.vystup/"analyza.json").open("x", encoding="utf-8") as file:
        json.dump(summary,file,ensure_ascii=False,indent=2)
    with (args.vystup/"kontrola_emailov.csv").open("x",encoding="utf-8-sig",newline="") as file:
        writer=csv.writer(file, delimiter=";")
        writer.writerow(["id","prompt","konfiguracia","seed","limit","stop_type",*MAIL_KEYS,"vsetky_polozky"])
        for r in rows:
            if r["id"] in email_scores:
                writer.writerow([r["id"],r["prompt_id"],r["configuration"],r["settings"]["seed"],r["settings"]["n_predict"],r["stop_type"],*(int(email_scores[r["id"]][k]) for k in MAIL_KEYS),int(full(r))])
    print("Both result files saved.")

if __name__ == "__main__":
    main()
