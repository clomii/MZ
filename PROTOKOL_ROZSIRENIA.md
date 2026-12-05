# Protokol experimentu generovania textu

## 1. Plán

Jeden experiment používa EuroLLM-9B-Instruct-2512 vo variante GGUF Q4_K_M a deväť slovenských promptov. Sadu tvoria príbehy P1, P4 a P5, vysvetlenia P2, P6 a P7 a formálne e-maily P3, P8 a P9. Plné znenia sú v [notebooku](FINAL/Generovanie_textu_LLM.ipynb).

Referencia B má teplotu 0,70 a top‑p 0,90. T02 a T12 menia teplotu na 0,20 a 1,20. P055 a P100 menia top‑p na 0,55 a 1,00. Každé vzorkovanie sa použije pri stropoch 128 a 512 tokenov so seedmi 17, 42 a 123. Držaním rovnakého promptu, seedu a vzorkovania vzniká 135 dvojíc pri porovnaní stropov. Celkovo je to 270 behov.

## 2. Generovanie

Experiment používa llama.cpp b12843, Vulkan, NVIDIA GeForce RTX 4070 Ti a kontext 2 048 tokenov. Poradie určuje seed 20261203. Prompty majú šablónu ChatML. Sampler aplikuje teplotu pred top‑p. Priložený súbor `FINAL/data/generovania.json` obsahuje nastavenia, identifikáciu modelu a váh, výstupy, tokeny a dôvody ukončenia.

## 3. Hodnotenie

Technické ukazovatele sa počítajú zo všetkých 270 behov. Notebook kontroluje dôvod ukončenia, počet tokenov, prefixy a identitu párov. Pri 90 e-mailových výstupoch overuje sedem textových vzorov. Obe verzie pravidiel pracujú s rovnakými odpoveďami. Upravená verzia po prezretí 18 výstupov doplnila tvar „december“, „so žiadosťou“ a „s prosbou“.

Zaslepená vzorka obsahuje po jednom seede pre každý prompt a vzorkovanie a oba stropy. Pre každý žáner sa v danom vzorkovaní použije každý seed raz. Výber používa seed 63127 a premiešanie anonymných kódov H01–H90 seed 821763. Jeden AI hodnotiteľ (Codex) pridelil odpovediam známky od 1 do 5 za zrozumiteľnosť, konzistenciu a relevantnosť. Ich celkové skóre je rovnomerný priemer. Pri e-mailoch sa osobitne posudzuje správnosť žiadosti a použiteľnosť. Známky so zdôvodneniami sú v `FINAL/data/hodnotenie.json`. Konfigurácia, seed, strop a automatické skóre boli pri hodnotení skryté. Dĺžka a prerušený koniec mohli strop naznačiť.

Párované porovnanie kvality medzi stropmi hodnotí rovnaký prompt, seed aj vzorkovanie. Priemery rôznych vzorkovaní pri spoločnom strope sú opisné. Seedy v rámci promptu sú opakovania a vo vzorke sa pri rôznom vzorkovaní môžu pre rovnaký prompt líšiť.

## 4. Reprodukcia

Otvor notebook v priečinku `FINAL`, vyber jadro Python 3.10 alebo novšie a použi **Run All**. Predvolené spustenie vyhodnotí priložené dáta. Ak nastavíš `PRIECINOK_EXPORTU` na novú cestu, uloží sa súhrn, kontrola e-mailov, priradené posudky aj zaslepené podklady.

Na nový beh sa nastaví `GENEROVAT = True` a lokálne cesty `SERVER` a `VAHY`. Notebook overí SHA-256 váh. Pre CPU sa použije `GPU_VRSTVY = 0`. Nové generovania aj anonymizované podklady vzniknú v novom priečinku. Posudky nových odpovedí sa pripoja cez `VLASTNE_HODNOTENIE`. Sú viazané na odtlačok konkrétneho súboru generovaní.
