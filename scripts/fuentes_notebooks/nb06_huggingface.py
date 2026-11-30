"""Notebook 06 · Práctica: redes neuronales con scikit-learn, PyTorch y Hugging Face.

Pensado para principiantes: todo el código ya está resuelto y cada celda tiene pocas líneas.
Los estudiantes ejecutan, miran y experimentan cambiando los números marcados con 🔧.
"""

from utilidades import construir

celdas = [
    ("md", """
# 06 · Práctica: redes neuronales con scikit-learn, PyTorch y Hugging Face

**Notebook de práctica** · Escuela de Machine Learning Honduras 2026

Hoy no hay que programar desde cero: **todo el código ya funciona**. Tu trabajo es ejecutar, mirar y **experimentar**.

1. **scikit-learn**: una red neuronal que reconoce dígitos escritos a mano, y otra que clasifica tumores de mama
2. **PyTorch**: la misma red de dígitos, ahora entrenada en la **GPU**
3. **Hugging Face**: modelos ya entrenados que reconocen dígitos, escriben texto y dibujan imágenes

**Antes de empezar:** *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4*. Ejecuta las celdas en orden con `Shift + Enter`.

> 🔧 Donde veas este símbolo, cambia los números y vuelve a ejecutar la celda. ¡No se rompe nada!
"""),
    ("code", """
import warnings
warnings.filterwarnings("ignore")      # ocultar avisos que no importan hoy

import numpy as np
import matplotlib.pyplot as plt
"""),

    # ------------------------------------------------------------------ Parte 1
    ("md", """
# Parte 1 · Una red neuronal con scikit-learn

## 1.1 Los datos: dígitos escritos a mano

scikit-learn trae **1797 imágenes pequeñas** (8 × 8 píxeles) de dígitos del 0 al 9, escritos a mano.
"""),
    ("code", """
from sklearn.datasets import load_digits

digitos = load_digits()
print(digitos.images.shape)      # (1797, 8, 8): 1797 imágenes de 8 × 8
"""),
    ("md", "Para la computadora, una imagen es solo una **tabla de números** (0 = blanco, 16 = negro):"),
    ("code", """
print(digitos.images[0])
print("Es un:", digitos.target[0])
"""),
    ("code", """
plt.imshow(digitos.images[0], cmap="gray_r")
plt.title(f"Es un {digitos.target[0]}")
plt.show()
"""),
    ("md", "Veamos 20 ejemplos con su respuesta correcta (la **etiqueta**):"),
    ("code", """
fig, ejes = plt.subplots(2, 10, figsize=(12, 3))
for i, eje in enumerate(ejes.flat):
    eje.imshow(digitos.images[i], cmap="gray_r")
    eje.set_title(digitos.target[i])
    eje.axis("off")
plt.show()
"""),
    ("md", "¿Hay más o menos la misma cantidad de imágenes de cada dígito?"),
    ("code", """
plt.bar(range(10), np.bincount(digitos.target))
plt.xticks(range(10))
plt.xlabel("dígito"); plt.ylabel("número de imágenes")
plt.show()
"""),
    ("md", """
## 1.2 Preparar los datos

- La red recibe cada imagen como una **lista de 64 números** (8 × 8). Los dividimos entre 16 para que queden entre 0 y 1.
- Separamos los datos: **80 % para entrenar** y **20 % para probar** con imágenes que la red nunca vio.
"""),
    ("code", """
from sklearn.model_selection import train_test_split

X = digitos.data / 16      # 1797 filas × 64 columnas
y = digitos.target         # la respuesta correcta: 0, 1, …, 9
X_entreno, X_prueba, y_entreno, y_prueba = train_test_split(X, y, test_size=0.2, random_state=0)
print("Para entrenar:", len(X_entreno), "imágenes · Para probar:", len(X_prueba), "imágenes")
"""),
    ("md", """
## 1.3 Crear y entrenar la red

Una red con **una capa oculta de 128 neuronas**: 64 entradas → 128 neuronas (ReLU) → 10 salidas (una por dígito).

`fit` entrena la red con descenso de gradiente, igual que en la sesión de teoría.
"""),
    ("code", """
from sklearn.neural_network import MLPClassifier

red = MLPClassifier(hidden_layer_sizes=(128,), learning_rate_init=0.001, max_iter=200, random_state=0)
red.fit(X_entreno, y_entreno)
"""),
    ("md", "La **estructura** de la red: cuántas neuronas conecta cada capa y cuántos números (parámetros) aprendió."),
    ("code", """
print(red)
for capa, pesos in enumerate(red.coefs_, start=1):
    print(f"Capa {capa}: {pesos.shape[0]} → {pesos.shape[1]} neuronas")
print("Parámetros:", sum(w.size for w in red.coefs_) + sum(b.size for b in red.intercepts_))
"""),
    ("md", """
## 1.4 La curva de aprendizaje

En cada **época** la red ve todos los datos de entrenamiento una vez. La **pérdida** mide cuánto se equivoca: debe bajar.
"""),
    ("code", """
plt.plot(red.loss_curve_)
plt.xlabel("época"); plt.ylabel("pérdida")
plt.title("La red aprende: el error baja")
plt.show()
"""),
    ("md", """
## 1.5 🔧 Experimenta

Cambia los números y vuelve a ejecutar. Anota la exactitud que obtienes: ¿cuál es tu mejor red?

- **Capas:** `(16,)` pocas neuronas · `(2,)` ¡poquísimas! · `(128, 64)` dos capas ocultas · `(256, 128, 64)` tres capas
- **Tasa de aprendizaje:** `0.0001`, `0.001`, `0.01`, `0.1`
- **Épocas:** `5`, `20`, `200`
"""),
    ("code", """
# 🔧 Cambia estos números
CAPAS = (128,)     # neuronas de cada capa oculta
TASA = 0.001       # tasa de aprendizaje: el tamaño de cada paso
EPOCAS = 200       # cuántas veces ve todos los datos

red = MLPClassifier(hidden_layer_sizes=CAPAS, learning_rate_init=TASA, max_iter=EPOCAS, random_state=0)
red.fit(X_entreno, y_entreno)
print("Exactitud con las imágenes de prueba:", red.score(X_prueba, y_prueba))
plt.plot(red.loss_curve_)
plt.xlabel("época"); plt.ylabel("pérdida")
plt.show()
"""),
    ("md", """
### 🔧 Comparar tasas de aprendizaje

Entrenamos la misma red con cuatro tasas de aprendizaje y dibujamos las cuatro curvas juntas. ¿Cuál baja más rápido? ¿Alguna es demasiado lenta o demasiado brusca? Prueba también otras tasas.
"""),
    ("code", """
for tasa in [0.0001, 0.001, 0.01, 0.1]:
    red_tasa = MLPClassifier(hidden_layer_sizes=(128,), learning_rate_init=tasa, max_iter=100, random_state=0)
    red_tasa.fit(X_entreno, y_entreno)
    plt.plot(red_tasa.loss_curve_, label=f"tasa {tasa}")
plt.xlabel("época"); plt.ylabel("pérdida"); plt.yscale("log"); plt.legend()
plt.show()
"""),
    ("md", """
## 1.6 ¿Qué tan bien funciona? Métricas de evaluación

Usamos las imágenes de **prueba**, que la red nunca vio al entrenar. (Si cambiaste los números arriba, estas métricas son de tu última red.)
"""),
    ("code", """
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

predicciones = red.predict(X_prueba)
print("Exactitud:", accuracy_score(y_prueba, predicciones))
"""),
    ("md", "La **matriz de confusión**: filas = dígito real, columnas = lo que dijo la red. Lo ideal es que todo esté en la diagonal."),
    ("code", """
ConfusionMatrixDisplay.from_predictions(y_prueba, predicciones, cmap="Greens")
plt.show()
"""),
    ("md", """
Para cada dígito: **precision** = de las veces que la red dijo «7», ¿cuántas eran 7? · **recall** = de todos los 7 reales, ¿cuántos encontró? · **f1-score** = un promedio de las dos.
"""),
    ("code", """
print(classification_report(y_prueba, predicciones))
"""),
    ("md", "¿En qué se equivoca? Estas son algunas imágenes de prueba que clasificó mal:"),
    ("code", """
errores = np.where(predicciones != y_prueba)[0]
print("Se equivocó en", len(errores), "de", len(y_prueba), "imágenes")
fig, ejes = plt.subplots(1, 8, figsize=(12, 2))
for eje, i in zip(ejes, errores):
    eje.imshow(X_prueba[i].reshape(8, 8), cmap="gray_r")
    eje.set_title(f"era {y_prueba[i]}, dijo {predicciones[i]}", fontsize=9)
for eje in ejes:
    eje.axis("off")
plt.show()
"""),

    # ------------------------------------------------------- Ejercicio 2: cáncer
    ("md", """
## 1.7 Segundo ejercicio: cáncer de mama

Ahora un problema médico real: decidir si un tumor es **maligno** o **benigno** a partir de **30 medidas** de sus células (radio, textura, área, …), tomadas de imágenes de microscopio. Son datos de 569 pacientes de la Universidad de Wisconsin (EE. UU., 1995).

> ⚠️ Es un ejercicio para aprender: este modelo **no sirve** para diagnosticar a nadie.
"""),
    ("code", """
from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer()
print(cancer.data.shape)       # 569 pacientes × 30 medidas
print(cancer.target_names)     # 0 = maligno (malignant), 1 = benigno (benign)
"""),
    ("md", "Esta vez los datos son una **tabla**. Las primeras 5 pacientes:"),
    ("code", """
import pandas as pd

tabla = pd.DataFrame(cancer.data, columns=cancer.feature_names)
tabla["diagnóstico"] = cancer.target_names[cancer.target]
tabla.head()
"""),
    ("code", """
tabla["diagnóstico"].value_counts().plot.bar(color=["green", "red"])
plt.ylabel("pacientes")
plt.show()
"""),
    ("md", "Una sola medida ya separa bastante bien los dos grupos: los tumores malignos suelen ser **más grandes**."),
    ("code", """
for clase, color in [("malignant", "red"), ("benign", "green")]:
    plt.hist(tabla[tabla["diagnóstico"] == clase]["mean radius"], bins=30, alpha=0.6, color=color, label=clase)
plt.xlabel("radio medio de las células"); plt.ylabel("pacientes"); plt.legend()
plt.show()
"""),
    ("code", """
for clase, color in [("malignant", "red"), ("benign", "green")]:
    filas = tabla["diagnóstico"] == clase
    plt.scatter(tabla[filas]["mean radius"], tabla[filas]["mean texture"], s=10, color=color, label=clase)
plt.xlabel("radio medio"); plt.ylabel("textura media"); plt.legend()
plt.show()
"""),
    ("md", """
**Preparar los datos.** Las 30 medidas tienen escalas muy distintas (el área llega a 2500; la suavidad es ~0.1). Las redes aprenden mejor si todas las columnas tienen una escala parecida, así que usamos `StandardScaler`. Ojo: el escalador se ajusta **solo** con los datos de entrenamiento.
"""),
    ("code", """
from sklearn.preprocessing import StandardScaler

X_entreno, X_prueba, y_entreno, y_prueba = train_test_split(cancer.data, cancer.target, test_size=0.2, random_state=0)
escalador = StandardScaler().fit(X_entreno)
X_entreno, X_prueba = escalador.transform(X_entreno), escalador.transform(X_prueba)
"""),
    ("md", "**Entrenar.** Una red pequeña: 30 entradas → 16 neuronas → 1 salida (la probabilidad de «benigno»)."),
    ("code", """
red_cancer = MLPClassifier(hidden_layer_sizes=(16,), learning_rate_init=0.001, max_iter=300, random_state=0)
red_cancer.fit(X_entreno, y_entreno)
print(red_cancer)
for capa, pesos in enumerate(red_cancer.coefs_, start=1):
    print(f"Capa {capa}: {pesos.shape[0]} → {pesos.shape[1]} neuronas")
"""),
    ("code", """
plt.plot(red_cancer.loss_curve_)
plt.xlabel("época"); plt.ylabel("pérdida")
plt.show()
"""),
    ("md", "**Evaluar.** En medicina no basta la exactitud: el error más grave es decir «benigno» cuando el tumor es **maligno**."),
    ("code", """
predicciones = red_cancer.predict(X_prueba)
print("Exactitud:", accuracy_score(y_prueba, predicciones))
ConfusionMatrixDisplay.from_predictions(y_prueba, predicciones, display_labels=cancer.target_names, cmap="Reds")
plt.show()
"""),
    ("code", """
print(classification_report(y_prueba, predicciones, target_names=cancer.target_names))
"""),
    ("md", "La red no solo dice «sí» o «no»: también da una **probabilidad**. Para las primeras 5 pacientes de prueba:"),
    ("code", """
probabilidades = red_cancer.predict_proba(X_prueba[:5])
print(pd.DataFrame(probabilidades, columns=cancer.target_names).round(3))
"""),
    ("md", """
### 🔧 Experimenta

Prueba `(2,)`, `(64, 32)`, otras tasas de aprendizaje o menos épocas. ¿Cambia el número de tumores malignos que la red no detecta (la casilla de la fila *malignant*, columna *benign*)?
"""),
    ("code", """
# 🔧 Cambia estos números
CAPAS = (16,)
TASA = 0.001
EPOCAS = 300

red_cancer = MLPClassifier(hidden_layer_sizes=CAPAS, learning_rate_init=TASA, max_iter=EPOCAS, random_state=0)
red_cancer.fit(X_entreno, y_entreno)
print("Exactitud:", red_cancer.score(X_prueba, y_prueba))
ConfusionMatrixDisplay.from_predictions(y_prueba, red_cancer.predict(X_prueba), display_labels=cancer.target_names, cmap="Reds")
plt.show()
"""),

    # ------------------------------------------------------------------ Parte 2
    ("md", """
# Parte 2 · La misma red con PyTorch, en la GPU

scikit-learn es ideal para empezar, pero las redes grandes (las de imágenes, texto, ChatGPT…) se programan con **PyTorch**, que puede entrenar en la **GPU**.

Vamos a construir **la misma red** de dígitos de la Parte 1: 64 entradas → 128 neuronas (ReLU) → 10 salidas.
"""),
    ("code", """
import torch
import torch.nn as nn

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
print("Vamos a entrenar en:", dispositivo)     # "cuda" significa GPU
"""),
    ("md", "Volvemos a los dígitos y los separamos igual que antes:"),
    ("code", """
X_entreno, X_prueba, y_entreno, y_prueba = train_test_split(digitos.data / 16, digitos.target, test_size=0.2, random_state=0)
"""),
    ("md", "PyTorch trabaja con **tensores**: son como los arreglos de NumPy, pero pueden vivir en la GPU. Con `.to(dispositivo)` los mandamos allá."),
    ("code", """
X_entreno = torch.tensor(X_entreno, dtype=torch.float32).to(dispositivo)
X_prueba = torch.tensor(X_prueba, dtype=torch.float32).to(dispositivo)
y_entreno = torch.tensor(y_entreno).to(dispositivo)
y_prueba = torch.tensor(y_prueba).to(dispositivo)
print(X_entreno.shape, "en", X_entreno.device)
"""),
    ("md", "## 2.1 El modelo: capas en fila con `nn.Sequential`"),
    ("code", """
torch.manual_seed(0)
modelo = nn.Sequential(
    nn.Linear(64, 128), nn.ReLU(),
    nn.Linear(128, 10))
modelo = modelo.to(dispositivo)
print(modelo)
print("Parámetros:", sum(p.numel() for p in modelo.parameters()))   # ¡los mismos que en scikit-learn!
"""),
    ("md", """
## 2.2 Entrenar

En scikit-learn todo esto pasaba dentro de `fit`. Aquí lo escribimos nosotros. En cada época:

1. **predecir** y medir el error (la pérdida)
2. calcular los **gradientes** con `backward()` (retropropagación)
3. **ajustar** los pesos con el optimizador

(Usamos todas las imágenes de entrenamiento en cada paso.)
"""),
    ("code", """
optimizador = torch.optim.Adam(modelo.parameters(), lr=0.001)
perdidas = []

for epoca in range(500):
    perdida = nn.functional.cross_entropy(modelo(X_entreno), y_entreno)   # 1. predecir y medir el error
    optimizador.zero_grad()
    perdida.backward()                                                    # 2. gradientes
    optimizador.step()                                                    # 3. ajustar los pesos
    perdidas.append(perdida.item())

print("Pérdida final:", perdidas[-1])
"""),
    ("code", """
plt.plot(perdidas)
plt.xlabel("época"); plt.ylabel("pérdida")
plt.show()
"""),
    ("md", "## 2.3 Evaluar"),
    ("code", """
with torch.no_grad():                                 # para predecir no hacen falta gradientes
    predicciones = modelo(X_prueba).argmax(dim=1)     # el dígito con el número más alto
print("Exactitud:", (predicciones == y_prueba).float().mean().item())
"""),
    ("code", """
ConfusionMatrixDisplay.from_predictions(y_prueba.cpu(), predicciones.cpu(), cmap="Blues")
plt.show()
"""),
    ("md", """
## 2.4 🔧 Experimenta

Guardamos la misma receta de entrenamiento en una función, para probar redes distintas con pocas líneas.
"""),
    ("code", """
def entrenar(modelo, tasa=0.001, epocas=500):
    optimizador = torch.optim.Adam(modelo.parameters(), lr=tasa)
    perdidas = []
    for epoca in range(epocas):
        perdida = nn.functional.cross_entropy(modelo(X_entreno), y_entreno)
        optimizador.zero_grad()
        perdida.backward()
        optimizador.step()
        perdidas.append(perdida.item())
    return perdidas


def exactitud(modelo):
    with torch.no_grad():
        return (modelo(X_prueba).argmax(dim=1) == y_prueba).float().mean().item()
"""),
    ("md", """
Ideas: cambia `128` por `16` o `512`, agrega una capa (`nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10)`), cambia la tasa (`0.0001`, `0.01`, `0.1`) o las épocas (`50`, `2000`).
"""),
    ("code", """
# 🔧 Cambia la red, la tasa y las épocas
otro_modelo = nn.Sequential(
    nn.Linear(64, 128), nn.ReLU(),
    nn.Linear(128, 64), nn.ReLU(),
    nn.Linear(64, 10)).to(dispositivo)
print(otro_modelo)

perdidas = entrenar(otro_modelo, tasa=0.001, epocas=500)
print("Exactitud:", exactitud(otro_modelo))
plt.plot(perdidas); plt.xlabel("época"); plt.ylabel("pérdida")
plt.show()
"""),
    ("md", """
> Con una red tan pequeña la GPU casi no se nota: copiar los datos tarda más que calcular. Con redes grandes (millones de parámetros, miles de imágenes) entrenar en GPU es **decenas de veces** más rápido.
"""),

    # ------------------------------------------------------------------ Parte 3
    ("md", """
# Parte 3 · Modelos ya entrenados con Hugging Face

[Hugging Face](https://huggingface.co/models) es como el "GitHub" de los modelos: hay **millones** de modelos que cualquiera puede descargar y usar. Con `pipeline` basta con decir la **tarea** y el **nombre del modelo**.

La primera vez, cada modelo se **descarga** (de unos MB a varios GB): puede tardar un poco.
"""),
    ("code", """
import torch
from transformers import pipeline

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
tipo = torch.float16 if dispositivo == "cuda" else torch.float32    # números más pequeños en la GPU: más rápido
"""),
    ("md", """
## 3.1 Un clasificador de dígitos del Hub

Este modelo es una red **convolucional** (como las de la sesión 5) entrenada con **MNIST**: 70 000 dígitos escritos a mano de 28 × 28 píxeles. Primero bajamos unas imágenes de prueba de MNIST:
"""),
    ("code", """
from datasets import load_dataset

mnist = load_dataset("ylecun/mnist", split="test[:10]")    # 10 imágenes de prueba
mnist[0]["image"].save("digito.png")
plt.imshow(mnist[0]["image"], cmap="gray"); plt.axis("off")
plt.show()
"""),
    ("code", """
clf = pipeline(
    "image-classification",
    model="kenil-patel-183/mnist-cnn-digit-classifier",
    trust_remote_code=True  # necesario: este modelo trae su propia clase de red convolucional
)

preds = clf("digito.png", top_k=1)
print(preds)  # por ejemplo: [{'label': '7', 'score': 0.998}]
"""),
    ("md", "La estructura de la red (compárala con la arquitectura de la sesión 5):"),
    ("code", """
print(clf.model)
"""),
    ("code", """
fig, ejes = plt.subplots(1, 10, figsize=(12, 2))
for eje, ejemplo in zip(ejes, mnist):
    respuesta = clf(ejemplo["image"], top_k=1)[0]
    eje.imshow(ejemplo["image"], cmap="gray"); eje.axis("off")
    eje.set_title(f"dijo {respuesta['label']}")
plt.show()
"""),
    ("md", "🔧 Cambia `top_k=1` por `top_k=3` para ver las tres respuestas más probables, o usa otra imagen (`mnist[5][\"image\"]`)."),
    ("code", """
clf(mnist[1]["image"], top_k=3)
"""),
    ("md", """
## 3.2 Un modelo de lenguaje que "piensa"

**DeepSeek-R1-Distill-Qwen-1.5B** tiene **1 500 millones** de parámetros (nuestra red de dígitos tenía 9 610). Es un modelo de **razonamiento**: antes de responder escribe su «pensamiento» y lo cierra con `</think>`.

En Colab con GPU tarda menos de un minuto; en una laptop sin GPU, unos minutos.
"""),
    ("code", """
chat = pipeline("text-generation", model="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", dtype=tipo, device=dispositivo)
print(chat.model)
"""),
    ("code", """
mensajes = [{"role": "user", "content": "¿Cuánto es 17 × 23? Explica paso a paso."}]
respuesta = chat(mensajes, max_new_tokens=600, do_sample=True, temperature=0.6)
texto = respuesta[0]["generated_text"][-1]["content"]
"""),
    ("code", """
pensamiento, _, final = texto.partition("</think>")
print("🤔 PENSAMIENTO:\\n", pensamiento.replace("<think>", "").strip())
print("\\n✅ RESPUESTA:\\n", final.strip() or "(se acabaron los tokens antes de responder: sube max_new_tokens)")
"""),
    ("md", """
> ¿En qué idioma "piensa"? ¿Acertó? (17 × 23 = 391.) Los modelos pequeños se equivocan con mucha seguridad: **siempre verifiquen**.

# 🔧 Para jugar

Estos experimentos son libres: no hay respuestas correctas. Cambia cosas, mira qué pasa y compártelo con tus compañeros.

## Experimento A · Cambia la pregunta y los parámetros

- Haz otra pregunta: un acertijo, un problema de matemáticas, «¿por qué el cielo es azul?»
- `temperature`: `0.1` (casi siempre lo mismo) o `1.2` (más creativo… y más disparates). Ejecuta dos veces la misma pregunta.
- `max_new_tokens`: con `100` el modelo no alcanza a terminar de pensar.
"""),
    ("code", """
# 🔧 Cambia la pregunta, la temperatura y max_new_tokens
mensajes = [{"role": "user", "content": "Tengo 3 manzanas, me como una y compro 5 más. ¿Cuántas tengo?"}]
texto = chat(mensajes, max_new_tokens=600, do_sample=True, temperature=0.6)[0]["generated_text"][-1]["content"]
print(texto)
"""),
    ("md", """
## Experimento B · Otro modelo de texto

Modelos más pequeños y rápidos (sin «pensamiento»): `Qwen/Qwen2.5-0.5B-Instruct` o `HuggingFaceTB/SmolLM2-360M-Instruct`. Compara su estructura (`print`) con la de DeepSeek: ¿cuántas capas tiene cada uno?
"""),
    ("code", """
# 🔧 Cambia el nombre del modelo y la pregunta
otro_chat = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct", dtype=tipo, device=dispositivo)
print(otro_chat.model)
"""),
    ("code", """
mensajes = [{"role": "user", "content": "Escribe un poema corto sobre Tegucigalpa."}]
print(otro_chat(mensajes, max_new_tokens=200, do_sample=True, temperature=0.7)[0]["generated_text"][-1]["content"])
"""),
    ("md", """
## Experimento C · Genera imágenes con SD-Turbo

**SD-Turbo** (Stability AI) es una versión pequeña y rápida de Stable Diffusion: dibuja una imagen de 512 × 512 en **un solo paso**. En Colab con GPU tarda unos segundos; en una laptop sin GPU, hasta un minuto. Usa la biblioteca `diffusers`, hermana de `transformers`.

Por dentro tiene tres redes: un **codificador de texto** (entiende tu frase), una **U-Net** (quita el ruido de una imagen pequeña de números, el *espacio latente*) y el **decodificador de un autocodificador** (convierte ese espacio latente en la imagen final, ¡como en la sesión 5!).
"""),
    ("code", """
%pip install -q diffusers
"""),
    ("code", """
from diffusers import AutoPipelineForText2Image

dibujante = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=tipo, variant="fp16").to(dispositivo)
print(dibujante)    # sus partes: codificador de texto, U-Net y autocodificador (vae)
"""),
    ("code", """
for parte in ["text_encoder", "unet", "vae"]:
    red_parte = getattr(dibujante, parte)
    print(f"{parte}: {sum(p.numel() for p in red_parte.parameters()):,} parámetros")
"""),
    ("code", """
# 🔧 Cambia la descripción (en inglés funciona mejor)
imagen = dibujante("a scarlet macaw flying over Mayan ruins, watercolor painting",
                   num_inference_steps=1, guidance_scale=0.0).images[0]
imagen
"""),
    ("md", """
La **semilla** decide el ruido inicial: la misma semilla da la misma imagen; otra semilla, otra imagen. 🔧 Cambia la descripción, las semillas o `num_inference_steps` (de 1 a 4).
"""),
    ("code", """
# 🔧 Cambia la descripción y las semillas
DESCRIPCION = "a cozy house on a green mountain in Honduras, studio photo, golden hour"

fig, ejes = plt.subplots(1, 4, figsize=(16, 4))
for semilla, eje in zip([0, 1, 2, 3], ejes):
    generador = torch.Generator(dispositivo).manual_seed(semilla)
    imagen = dibujante(DESCRIPCION, num_inference_steps=1, guidance_scale=0.0, generator=generador).images[0]
    eje.imshow(imagen); eje.set_title(f"semilla {semilla}"); eje.axis("off")
plt.show()
"""),
    ("md", """
> **Para pensar:** este modelo aprendió con millones de imágenes de internet descargadas sin permiso de sus autores (LAION, sesión 5). No generen imágenes de personas reales ni las hagan pasar por fotos verdaderas.

## Experimento D · Busca tu propio modelo en el Hub

1. Entra a [huggingface.co/models](https://huggingface.co/models) y elige una tarea en el menú de la izquierda (*Translation*, *Text Classification*, *Image Classification*, …).
2. Copia el **nombre** de un modelo (por ejemplo `nlptown/bert-base-multilingual-uncased-sentiment`).
3. Pégalo en la celda de abajo con su tarea, y mira su estructura con `print`.

Algunas ideas: `"text-classification"` con `nlptown/bert-base-multilingual-uncased-sentiment` (opiniones de 1 a 5 estrellas) · `"fill-mask"` con `dccuchile/bert-base-spanish-wwm-cased` (BETO: escribe una frase con `[MASK]`) · `"image-classification"` con `google/vit-base-patch16-224` (dale la ruta de una foto que subas a Colab).
"""),
    ("code", """
# 🔧 Cambia la tarea, el modelo y el texto
mi_modelo = pipeline("text-classification", model="nlptown/bert-base-multilingual-uncased-sentiment", device=dispositivo)
print(mi_modelo.model)
mi_modelo("¡Me encantó aprender inteligencia artificial en Honduras!")
"""),
    ("md", """
---

## Resumen

- **scikit-learn**: una red neuronal en pocas líneas (`MLPClassifier`, `fit`, `predict`). Siempre se evalúa con datos que la red **no vio**.
- **PyTorch**: la misma red con `nn.Sequential`; el entrenamiento es un bucle de *predecir → pérdida → gradientes → ajustar*, y puede correr en la **GPU**.
- **Hugging Face**: miles de modelos ya entrenados con `pipeline` (tarea + nombre del modelo): dígitos, texto, imágenes, traducción…

**Para seguir aprendiendo (gratis):** Curso de Hugging Face (huggingface.co/learn) · Tutoriales de PyTorch (pytorch.org/tutorials) · Guía de scikit-learn (scikit-learn.org)
"""),
]

if __name__ == "__main__":
    construir("06_huggingface", celdas, gpu=True, soluciones=False)
