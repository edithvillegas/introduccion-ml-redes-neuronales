"""
Precalcula los pesos de atención de BETO para la diapositiva «Atención real en BETO»
(presentación 07) y los guarda en diapositivas/datos/atencion_beto.json.

Idea: pares mínimos de frases que solo cambian en UNA palabra (un artículo, un pronombre o un
adjetivo). El género de esa palabra decide a qué sustantivo se refiere:
    «… menos que el de Luis» → el carro        «… menos que la de Luis» → la moto
Se busca, entre las 144 cabezas de BETO (12 capas × 12 cabezas), la que mejor conecta la palabra
con su sustantivo en TODAS las frases (la que maximiza el peor margen «referente − alternativa»),
y se guarda el mapa de atención completo de esa cabeza para cada frase.

Uso (necesita torch y transformers; descarga BETO, ~440 MB):
    python scripts/precalcular_atencion_beto.py
"""

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "diapositivas" / "datos" / "atencion_beto.json"
MODELO = "dccuchile/bert-base-spanish-wwm-cased"

# (nombre del par, [(frase, palabra que pregunta, n-ésima aparición, referente, alternativa), …])
PARES = [
    ("Artículo: «el» o «la»", [
        ("Mi carro es más rápido que la moto de Ana, pero menos que el de Luis.", "el", 0, "carro", "moto"),
        ("Mi carro es más rápido que la moto de Ana, pero menos que la de Luis.", "la", 1, "moto", "carro"),
    ]),
    ("Pronombre: «lo» o «la»", [
        ("Puse el libro en la mochila y luego lo perdí.", "lo", 0, "libro", "mochila"),
        ("Puse el libro en la mochila y luego la perdí.", "la", 1, "mochila", "libro"),
    ]),
    ("Adjetivo: «alto» o «pequeña»", [
        ("El trofeo no cabe en la maleta porque es demasiado alto.", "alto", 0, "trofeo", "maleta"),
        ("El trofeo no cabe en la maleta porque es demasiado pequeña.", "pequeña", 0, "maleta", "trofeo"),
    ]),
]

tok = AutoTokenizer.from_pretrained(MODELO)
enc = AutoModel.from_pretrained(MODELO, attn_implementation="eager").eval()

casos = []
for nombre, variantes in PARES:
    for frase, palabra, n, referente, alternativa in variantes:
        ids = tok(frase, return_tensors="pt")
        tokens = tok.convert_ids_to_tokens(ids["input_ids"][0])
        with torch.no_grad():
            att = enc(**ids, output_attentions=True).attentions      # capas × (1, cabezas, n, n)
        att = torch.stack([a[0] for a in att]).numpy()               # capas × cabezas × n × n
        i_q = [i for i, t in enumerate(tokens) if t == palabra][n]
        casos.append(dict(par=nombre, frase=frase, tokens=tokens, pregunta=i_q,
                          referente=tokens.index(referente), alternativa=tokens.index(alternativa), att=att))

# Cabeza que mejor separa referente y alternativa en el PEOR de los casos
margen = np.stack([c["att"][:, :, c["pregunta"], c["referente"]] - c["att"][:, :, c["pregunta"], c["alternativa"]]
                   for c in casos])                                  # casos × capas × cabezas
capa, cabeza = np.unravel_index(np.argmax(margen.min(axis=0)), margen.shape[1:])
print(f"Cabeza elegida: capa {capa + 1}, cabeza {cabeza + 1} (peor margen {margen.min(axis=0)[capa, cabeza]:.2f})")

datos = {"modelo": MODELO, "capa": int(capa) + 1, "cabeza": int(cabeza) + 1, "pares": []}
for nombre, _ in PARES:
    variantes = []
    for c in (c for c in casos if c["par"] == nombre):
        mapa = c["att"][capa, cabeza]                               # mapa completo (n × n) de esa cabeza
        fila = mapa[c["pregunta"]]
        variantes.append({"frase": c["frase"], "tokens": c["tokens"], "pregunta": c["pregunta"],
                          "referente": c["referente"], "alternativa": c["alternativa"],
                          "mapa": np.round(mapa, 3).tolist()})
        print(f"  «{c['tokens'][c['pregunta']]}» → «{c['tokens'][c['referente']]}» {fila[c['referente']]:.2f}, "
              f"«{c['tokens'][c['alternativa']]}» {fila[c['alternativa']]:.2f}   | {c['frase']}")
    datos["pares"].append({"nombre": nombre, "variantes": variantes})

with open(SALIDA, "w", encoding="utf-8") as f:
    json.dump(datos, f, ensure_ascii=False, separators=(",", ":"))
print("✓", SALIDA.relative_to(RAIZ))
