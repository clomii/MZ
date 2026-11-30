"""Generovanie a sumarizácia experimentu s modelom EuroLLM-9B-Instruct-2512."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import random
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener


MODEL_NAME = "utter-project/EuroLLM-9B-Instruct-2512"
MODEL_REPO = "mradermacher/EuroLLM-9B-Instruct-2512-GGUF"
MODEL_REVISION = "5138603fccb9dc1f35c25cfd1a4981a78617e9ff"
MODEL_SHA256 = "fe9b50d4ba67eb0131f1ceeaab2e56ea8fb6b2bbc37391d3219c791c3b140a28"
SEEDS = (17, 42, 123)
ORDER_SEED = 20261129
CONTEXT_SIZE = 2048
THREADS = 8
SAMPLERS = ["temperature", "top_p"]
CRITERIA = ("zrozumitelnost", "konzistencia", "relevantnost")

PROMPTS = {
    "P1": (
        "Napíš krátky príbeh po slovensky v 5 až 7 vetách. Lea pri zatváraní "
        "mestskej knižnice nájde medzi knihami tajomný kľúč. Vysvetli v príbehu, "
        "čo kľúč otvára, a zakonči ho prekvapivým, ale logickým odhalením. "
        "Nepíš nadpis."
    ),
    "P2": (
        "Vysvetli po slovensky žiakovi základnej školy, prečo sa na vonkajšej "
        "strane pohára so studenou vodou tvoria kvapky. Použi pojem kondenzácia, "
        "vysvetli, odkiaľ pochádza voda v kvapkách, a pridaj jeden podobný "
        "príklad zo života. Napíš jeden krátky odsek."
    ),
    "P3": (
        "Napíš po slovensky krátky formálny e-mail vyučujúcemu. Požiadaj o posun "
        "termínu odovzdania seminárnej práce z 10. decembra na 13. decembra "
        "pre technickú poruchu počítača. Uveď predmet, oslovenie, prosbu "
        "a poďakovanie. Podpíš sa menom Alex Novák."
    ),
}

# Každá alternatíva sa od konfigurácie B líši práve jedným parametrom.
# Poradie hodnôt v trojici je temperature, top_p, n_predict.
CONFIGURATIONS = {
    "B": (0.70, 0.90, 128),
    "T02": (0.20, 0.90, 128),
    "T12": (1.20, 0.90, 128),
    "P055": (0.70, 0.55, 128),
    "P100": (0.70, 1.00, 128),
    "L48": (0.70, 0.90, 48),
    "L240": (0.70, 0.90, 240),
}


def http_json(opener, base_url, route, payload=None, timeout=180):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        base_url + route, data=data, headers={"Content-Type": "application/json"}
    )
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def wait_until_ready(server, opener, base_url):
    deadline = time.monotonic() + 120
    while server.poll() is None and time.monotonic() < deadline:
        try:
            if http_json(opener, base_url, "/health", timeout=2)["status"] == "ok":
                return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.25)
    raise RuntimeError("llama-server sa nespustil alebo nedokončil načítanie modelu.")


def run_trials(opener, base_url):
    """Formátuje prompty, spustí vzorkovanie a vráti surové odpovede."""
    # ChatML podľa chat_template.jinja pôvodného modelu EuroLLM.
    formatted = {
        prompt_id: f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        for prompt_id, text in PROMPTS.items()
    }
    prompt_tokens = {}
    for prompt_id, text in formatted.items():
        tokens = http_json(
            opener, base_url, "/tokenize",
            {"content": text, "add_special": False, "parse_special": True, "with_pieces": True},
        )["tokens"]
        pieces = [token["piece"] for token in tokens]
        if pieces.count("<|im_start|>") != 2 or pieces.count("<|im_end|>") != 1:
            raise RuntimeError(f"Neočakávaná tokenizácia chatovej šablóny pre {prompt_id}.")
        prompt_tokens[prompt_id] = [token["id"] for token in tokens]

    trials = list(itertools.product(PROMPTS, CONFIGURATIONS, SEEDS))
    random.Random(ORDER_SEED).shuffle(trials)
    generations = []
    for index, (prompt_id, configuration, seed) in enumerate(trials, start=1):
        temperature, top_p, limit = CONFIGURATIONS[configuration]
        requested = {
            "temperature": temperature,
            "top_p": top_p,
            "n_predict": limit,
            "seed": seed,
            "samplers": SAMPLERS,
        }
        result = http_json(
            opener, base_url, "/completion",
            {
                "prompt": prompt_tokens[prompt_id],
                **requested,
                "cache_prompt": False,
                "stream": False,
                "return_tokens": True,
            },
        )
        actual = {key: result["generation_settings"][key] for key in requested}
        for key, value in requested.items():
            equal = (
                math.isclose(actual[key], value, rel_tol=1e-6)
                if isinstance(value, float) else actual[key] == value
            )
            if not equal:
                raise RuntimeError(f"Parameter {key}: očakávané {value}, použité {actual[key]}.")
        if result["truncated"] or result["stop_type"] not in ("eos", "limit"):
            raise RuntimeError(f"Neočakávané ukončenie generovania pri vzorke {index}.")

        generations.append({
            "id": f"V{index:02}",
            "prompt_id": prompt_id,
            "configuration": configuration,
            "settings": requested,
            "text": result["content"],
            "token_ids": result["tokens"],
            "tokens_predicted": result["tokens_predicted"],
            "prompt_tokens": result["tokens_evaluated"],
            "stop_type": result["stop_type"],
        })
        print(f"Vygenerované {index}/{len(trials)}", flush=True)
    return formatted, generations


def generate(args):
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Výstupný priečinok už existuje: {output}. Zvoľ inú cestu.")

    model = args.model.resolve(strict=True)
    server_path = args.server.resolve(strict=True)
    digest = hashlib.sha256()
    with model.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != MODEL_SHA256:
        raise ValueError("SHA-256 modelu sa líši od modelu použitého v experimente.")

    # Server počúva iba na tomto počítači a skončí spolu so skriptom.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    server_version = subprocess.check_output(
        [str(server_path), "--version"], stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace", creationflags=no_window, timeout=20,
    ).strip()
    command = [
        str(server_path), "--model", str(model), "--host", "127.0.0.1",
        "--port", str(port), "--ctx-size", str(CONTEXT_SIZE), "--parallel", "1",
        "--threads", str(THREADS), "--n-gpu-layers", str(args.gpu_layers),
        "--verbosity", "4",
    ]
    started = datetime.now(timezone.utc)
    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, creationflags=no_window
        )
        try:
            wait_until_ready(server, opener, base_url)
            formatted, generations = run_trials(opener, base_url)
        except Exception:
            log.seek(max(0, log.seek(0, 2) - 6000))
            print(log.read().decode("utf-8", errors="replace"))
            raise
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=10)
        log.seek(0)
        device_log = [
            line.strip() for line in log.read().decode("utf-8", errors="replace").splitlines()
            if "using device" in line or "offloaded " in line
        ]

    configurations = {
        name: {"temperature": t, "top_p": p, "n_predict": limit}
        for name, (t, p, limit) in CONFIGURATIONS.items()
    }
    record = {
        "model": MODEL_NAME,
        "weights_repo": MODEL_REPO,
        "weights_revision": MODEL_REVISION,
        "weights_sha256": digest.hexdigest(),
        "server_version": server_version,
        "device_log": device_log,
        "os": platform.system(),
        "python_version": platform.python_version(),
        "threads": THREADS,
        "gpu_layers": args.gpu_layers,
        "context_size": CONTEXT_SIZE,
        "started_utc": started.isoformat(),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": SEEDS,
        "order_seed": ORDER_SEED,
        "prompts": PROMPTS,
        "formatted_prompts": formatted,
        "configurations": configurations,
        "generations": generations,
    }
    output.mkdir(parents=True)
    target = output / "generovania.json"
    target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(target)


def summarize(args):
    data = json.loads(args.generations.read_text(encoding="utf-8"))
    generations = data["generations"]
    with args.ratings.open(encoding="utf-8-sig", newline="") as file:
        ratings = list(csv.DictReader(file, delimiter=";"))
    expected = {row["id"] for row in generations}
    if len(ratings) != len(generations) or {row["id"] for row in ratings} != expected:
        raise ValueError("Každé generovanie musí mať práve jeden riadok hodnotenia.")
    scores = {row["id"]: [int(row[key]) for key in CRITERIA] for row in ratings}
    if any(not 1 <= score <= 5 for values in scores.values() for score in values):
        raise ValueError("Skóre musí byť celé číslo od 1 do 5.")

    def decimal(value):
        return f"{value:.2f}".replace(".", ",")

    with args.output.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow([
            "konfiguracia", "pocet", "priemer_tokenov", "ukoncene_limitom",
            *CRITERIA, "celkove_skore",
        ])
        for configuration in data["configurations"]:
            group = [row for row in generations if row["configuration"] == configuration]
            values = [scores[row["id"]] for row in group]
            writer.writerow([
                configuration, len(group), decimal(mean(row["tokens_predicted"] for row in group)),
                sum(row["stop_type"] == "limit" for row in group),
                *(decimal(mean(column)) for column in zip(*values)),
                decimal(mean(score for row in values for score in row)),
            ])
    print(args.output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("generuj", help="spustí 63 generovaní")
    run.add_argument("--server", type=Path, required=True, help="cesta k llama-server.exe")
    run.add_argument("--model", type=Path, required=True, help="cesta k súboru modelu GGUF")
    run.add_argument("--output", type=Path, default=Path("vysledky-zopakovane"))
    run.add_argument("--gpu-layers", type=int, default=0, help="0 pre CPU, 99 pre celý model na GPU")
    run.set_defaults(action=generate)
    stats = commands.add_parser("sumarizuj", help="vypočíta priemery z JSON a CSV")
    stats.add_argument("--generations", type=Path, required=True)
    stats.add_argument("--ratings", type=Path, required=True)
    stats.add_argument("--output", type=Path, required=True, help="cesta k novému súboru CSV")
    stats.set_defaults(action=summarize)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
