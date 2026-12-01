"""
Diagramas SVG (y piezas interactivas) para la presentación 07 · Transformers y modelos de lenguaje.

Cada función devuelve un texto SVG o HTML. En la presentación se muestran con `display(HTML(...))`.
Los ejemplos son ilustrativos (pesos y probabilidades inventados con fines didácticos).
"""

import html

from graficas import (ABETO, ARTICO, CHICLE, CORAL, CORAL_OSCURO, ENCAJE, GRIS, PAVO_REAL, PISTACHO, SALVIA, ZAFIRO,
                      mezclar, oscurecer, texto_sobre)

MONO = "JetBrains Mono, monospace"
FUNC = "#DDEEED"                      # color de las palabras funcionales (el, del, en…)

# ---------------------------------------------------------------- íconos (viewBox 0 0 100 80)
ICONOS = {
    "banca": '<path d="M12 14 H88 M12 28 H88 M20 14 V46 M80 14 V46 M16 46 L12 74 M84 46 L88 74"/>'
             '<path d="M6 46 H94" stroke-width="8"/>',
    "parque": '<circle cx="38" cy="30" r="22"/><path d="M38 52 V74"/><circle cx="76" cy="46" r="13"/>'
              '<path d="M76 59 V74"/><path d="M8 74 H94"/>',
    "edificio": '<path d="M10 26 L50 6 L90 26 Z"/>'
                '<path d="M14 32 H86 M24 38 V61 M41 38 V61 M59 38 V61 M76 38 V61 M14 67 H86 M8 74 H92"/>',
    "billete": '<rect x="6" y="16" width="88" height="50" rx="6"/><circle cx="50" cy="41" r="12"/>'
               '<path d="M16 26 H26 M74 56 H84"/>',
}


def icono(nombre, x, y, ancho=80, color=ABETO, opacidad=1.0):
    """Ícono de línea con su esquina superior izquierda en (x, y)."""
    s = ancho / 100
    return (f'<g transform="translate({x:.1f} {y:.1f}) scale({s:.3f})" fill="none" stroke="{color}" stroke-width="5" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="{opacidad}">{ICONOS[nombre]}</g>')


def icono_ambiguo(cx, y, ancho=56):
    """Los dos significados posibles de «banco» (banca ? edificio), centrados en cx."""
    return (icono("banca", cx - ancho - 12, y, ancho, GRIS, 0.6) + texto(cx, y + ancho * 0.55, "?", 34, GRIS, peso=700)
            + icono("edificio", cx + 12, y, ancho, GRIS, 0.6))


def texto(x, y, t, tam=24, color=PAVO_REAL, peso=400, ancla="middle", familia=None, estilo=None, extra=""):
    fam = f' font-family="{familia}"' if familia else ""
    est = f' font-style="{estilo}"' if estilo else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{tam}" fill="{color}" font-weight="{peso}" '
            f'text-anchor="{ancla}" dominant-baseline="middle"{fam}{est}{extra}>{t}</text>')


def flecha(x0, y0, x1, y1, color=GRIS, ancho=3, guion=None):
    """Línea con punta de flecha dibujada a mano (sin <marker>, para no depender de identificadores)."""
    import math
    ang = math.atan2(y1 - y0, x1 - x0)
    p = 13
    a1 = (x1 - p * math.cos(ang - 0.45), y1 - p * math.sin(ang - 0.45))
    a2 = (x1 - p * math.cos(ang + 0.45), y1 - p * math.sin(ang + 0.45))
    dash = f' stroke-dasharray="{guion}"' if guion else ""
    return (f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{color}" stroke-width="{ancho}"{dash}/>'
            f'<path d="M{a1[0]:.1f} {a1[1]:.1f} L{x1:.1f} {y1:.1f} L{a2[0]:.1f} {a2[1]:.1f}" fill="none" stroke="{color}" '
            f'stroke-width="{ancho}" stroke-linecap="round" stroke-linejoin="round"/>')


def chip(cx, cy, t, color, tam=26, alto=50, mono=False, ancho=None):
    """Una palabra o token dentro de una cajita redondeada, centrada en (cx, cy)."""
    ancho = ancho or max(56, len(t) * tam * (0.62 if mono else 0.56) + 30)
    fam = MONO if mono else None
    return (f'<rect x="{cx - ancho / 2:.1f}" y="{cy - alto / 2:.1f}" width="{ancho:.1f}" height="{alto}" rx="12" '
            f'fill="{color}" stroke="rgba(5,50,41,0.18)" stroke-width="2"/>'
            + texto(cx, cy + 1, html.escape(t), tam, texto_sobre(color) if color not in (FUNC, ENCAJE) else PAVO_REAL, 600,
                    familia=fam))


def vector(x, y, color, valores, celda=30, opacidad=1.0, ancho=None):
    """Una columna de celdas (un vector); la intensidad de cada celda es su valor entre 0 y 1."""
    ancho = ancho or celda
    partes = []
    for k, v in enumerate(valores):
        partes.append(f'<rect x="{x:.1f}" y="{y + k * celda:.1f}" width="{ancho}" height="{celda - 3}" rx="4" '
                      f'fill="{color}" fill-opacity="{0.18 + 0.82 * v:.2f}"/>')
    return f'<g opacity="{opacidad:.2f}">{"".join(partes)}</g>'


def vector_mezcla(x, y, colores, pesos, n=5, celda=30, ancho=44):
    """Columna cuyas celdas están hechas de franjas proporcionales a los pesos (la mezcla de la atención)."""
    partes = []
    colores, pesos = zip(*[(c, w) for c, w in zip(colores, pesos) if w > 0])   # las palabras con peso 0 no aportan
    total = sum(pesos)
    for k in range(n):
        xx = x
        for c, w in zip(colores, pesos):
            ww = ancho * w / total
            partes.append(f'<rect x="{xx:.1f}" y="{y + k * celda:.1f}" width="{ww + 0.4:.1f}" height="{celda - 3}" fill="{c}"/>')
            xx += ww
    borde = (f'<rect x="{x - 1:.1f}" y="{y - 1:.1f}" width="{ancho + 2}" height="{n * celda - 1}" rx="5" fill="none" '
             f'stroke="{PAVO_REAL}" stroke-width="2"/>')
    return "".join(partes) + borde


def svg(ancho, alto, contenido, clase="diagrama-svg", vista=None, estilo=""):
    vista = vista or f"0 0 {ancho} {alto}"
    return (f'<svg class="{clase}" viewBox="{vista}" width="{ancho}" height="{alto}" xmlns="http://www.w3.org/2000/svg" '
            f'style="font-family: inherit; {estilo}">{contenido}</svg>')


def escala_secuencial(v):
    """Color de la escala secuencial de la escuela para v entre 0 y 1 (para dibujar mapas de atención en SVG)."""
    paradas = [(0, ENCAJE), (0.2, ARTICO), (0.45, ZAFIRO), (0.75, ABETO), (1, PAVO_REAL)]
    v = max(0.0, min(1.0, v))
    for (a, ca), (b, cb) in zip(paradas, paradas[1:]):
        if v <= b:
            t = (v - a) / (b - a)
            ra, ga, ba = (int(ca[i:i + 2], 16) for i in (1, 3, 5))
            rb, gb, bb = (int(cb[i:i + 2], 16) for i in (1, 3, 5))
            return "#" + "".join(f"{round(p + (q - p) * t):02x}" for p, q in ((ra, rb), (ga, gb), (ba, bb)))
    return paradas[-1][1]


# ---------------------------------------------------------------- el ejemplo «el dinero del banco»
FRASE = ["el", "dinero", "del", "banco"]
COLOR_PALABRA = {"el": FUNC, "del": FUNC, "dinero": CORAL, "banco": ZAFIRO, "parque": SALVIA}
# Pesos ilustrativos del mapa de atención (cada fila suma 1). Para simplificar, los pesos muy pequeños
# (los que da el softmax a las palabras que casi no importan) se redondean a 0.
ATENCION = [[1.0, 0.0, 0.0, 0.0],
            [0.0, 0.7, 0.0, 0.3],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.4, 0.0, 0.6]]
VALORES = {"el": [0.3, 0.2, 0.4, 0.2, 0.3], "dinero": [0.9, 0.4, 0.8, 0.2, 0.7],
           "del": [0.2, 0.4, 0.2, 0.3, 0.2], "banco": [0.5, 0.8, 0.3, 0.9, 0.4]}


def color_vector(w):
    """Color de los vectores de una palabra (gris para las palabras funcionales)."""
    return GRIS if w in ("el", "del") else COLOR_PALABRA[w]


def panel_atencion():
    """Panel «atención» del transformer interactivo: banco′ = 0.4 × dinero + 0.6 × banco (los pesos 0 no aparecen)."""
    pesos = ATENCION[3]
    terminos = [(w, peso) for w, peso in zip(FRASE, pesos) if peso > 0]
    p = [texto(40, 185, "banco′ =", 30, PAVO_REAL, 700, "start")]
    x = 190
    for k, (w, peso) in enumerate(terminos):
        p.append(texto(x + 60, 185, f"{peso:.1f} ×", 28, CORAL_OSCURO, 700, "end"))
        cx = x + 98
        p.append(vector(cx - 18, 110, color_vector(w), VALORES[w]))
        if w == "dinero":
            p.append(icono("billete", cx - 30, 28, 60))
        elif w == "banco":
            p.append(icono_ambiguo(cx, 34, 40))
        p.append(texto(cx, 285, w, 22, PAVO_REAL, 600))
        if k < len(terminos) - 1:
            p.append(texto(cx + 62, 185, "+", 32, GRIS, 700))
        x += 200
    p.append(texto(x + 4, 185, "=", 34, PAVO_REAL, 700))
    xr = x + 40
    p.append(vector_mezcla(xr, 110, [color_vector(w) for w in FRASE], pesos))
    p.append(icono("edificio", xr - 16, 28, 76, CORAL_OSCURO))
    p.append(texto(xr + 22, 285, "banco′", 22, CORAL_OSCURO, 700))
    p.append(texto(xr + 22, 315, "institución financiera", 18, GRIS))
    p.append(texto(380, 375, "Y = A · V: cada fila del mapa de atención dice cuánto tomar de cada palabra", 20, GRIS))
    p.append(texto(380, 405, "(«el» y «del» tienen peso 0 para «banco»: no aportan nada)", 18, GRIS, estilo="italic"))
    return svg(900, 430, "".join(p), vista="0 0 760 430")


# ---------------------------------------------------------------- «El mecanismo de atención» (animado con fragmentos)
MATE = "STIX Two Math, Cambria Math, Latin Modern Math, Times New Roman, serif"   # letra de las fórmulas
D_K = 4                                                                        # tamaño de q y k (4 casillas)
X_EMB = {"el": [0.3, 0.2, 0.4, 0.2], "dinero": [0.9, 0.4, 0.8, 0.2],
         "del": [0.2, 0.4, 0.2, 0.3], "banco": [0.5, 0.8, 0.3, 0.9]}
Q_VEC = {w: [x[1], x[3], x[0], x[2]] for w, x in X_EMB.items()}   # q = W_Q x, k = W_K x, v = W_V x (dibujos ilustrativos)
K_VEC = {w: [x[2], x[0], x[3], x[1]] for w, x in X_EMB.items()}
V_VEC = {w: [x[3], x[1], x[2], x[0]] for w, x in X_EMB.items()}
# Puntajes QKᵀ ilustrativos, elegidos para que softmax(QKᵀ / √d_k), redondeado a un decimal, dé exactamente ATENCION
PUNTAJES = [[10, 1, 1, 1],
            [1, 8, 1, 6],
            [1, 1, 10, 1],
            [1, 7, 1, 8]]


def _softmax(fila, escala):
    import math
    e = [math.exp(v / escala) for v in fila]
    return [v / sum(e) for v in e]


assert all([round(v, 1) for v in _softmax(f, D_K ** 0.5)] == a for f, a in zip(PUNTAJES, ATENCION)), \
    "Los puntajes ilustrativos no reproducen el mapa de atención"


def vector_h(x, y, color, valores, celda=20, alto=22):
    """Un vector acostado (fila de casillas), para dibujar Q como filas."""
    return "".join(f'<rect x="{x + k * celda:.1f}" y="{y:.1f}" width="{celda - 3}" height="{alto}" rx="4" fill="{color}" '
                   f'fill-opacity="{0.18 + 0.82 * v:.2f}"/>' for k, v in enumerate(valores))


def _frag(contenido, indice, clase="fragment", estilo=""):
    st = f' style="{estilo}"' if estilo else ""
    return f'<g class="{clase}" data-fragment-index="{indice}"{st}>{contenido}</g>'


def _mate(x, y, partes, tam=40, ancla="middle", color=PAVO_REAL):
    """Texto de fórmula: `partes` es una lista de (texto, cursiva, desplazamiento vertical, tamaño relativo)."""
    tspans = []
    dy_prev = 0
    for t, cursiva, dy, rel in partes:
        est = ' font-style="italic"' if cursiva else ""
        tam_t = f' font-size="{tam * rel:.0f}"' if rel != 1 else ""
        tspans.append(f'<tspan dy="{dy - dy_prev}"{est}{tam_t}>{t}</tspan>')
        dy_prev = dy
    return (f'<text x="{x}" y="{y}" font-size="{tam}" fill="{color}" text-anchor="{ancla}" dominant-baseline="middle" '
            f'font-family="{MATE}">{"".join(tspans)}</text>')


def html_mecanismo_atencion():
    """
    Diapositiva animada (con fragmentos de reveal.js) del mecanismo de atención con «el dinero del banco»:
      0. la ecuación y los vectores x de cada palabra
      1. cada x da tres vectores: consulta q, clave k y valor v
      2. se resalta QKᵀ: la cuadrícula de puntajes q · k
      3. se resalta softmax(QKᵀ/√d_k): aparece el mapa de atención (fila por fila)
      4. se resalta V: la fila de «banco» del mapa mezcla los valores → banco′
    """
    p = []
    # ---------------- la ecuación (con los rectángulos de resaltado debajo del texto)
    p.append(_frag(f'<rect x="806" y="16" width="70" height="46" rx="8" fill="{CHICLE}" stroke="{CORAL}" stroke-width="3"/>',
                   2, "fragment current-visible"))
    p.append(_frag(f'<rect x="616" y="6" width="292" height="122" rx="12" fill="{ARTICO}" stroke="{ZAFIRO}" stroke-width="3"/>', 3))
    p.append(_frag(f'<rect x="916" y="38" width="48" height="62" rx="8" fill="{CHICLE}" stroke="{CORAL}" stroke-width="3"/>', 4))
    p.append(_mate(600, 70, [("Atención(", False, 0, 1), ("Q", True, 0, 1), (", ", False, 0, 1), ("K", True, 0, 1),
                             (", ", False, 0, 1), ("V", True, 0, 1), (") =", False, 0, 1)], 44, "end"))
    p.append(_mate(626, 70, [("softmax", False, 0, 1)], 44, "start"))
    p.append(_mate(782, 66, [("(", False, 0, 1)], 96))
    p.append(_mate(841, 40, [("QK", True, 0, 1), ("T", False, -14, 0.62)], 40))
    p.append(f'<line x1="806" y1="68" x2="876" y2="68" stroke="{PAVO_REAL}" stroke-width="2.5"/>')
    p.append(_mate(830, 100, [("√", False, 0, 1)], 36))
    p.append(f'<line x1="842" y1="82" x2="874" y2="82" stroke="{PAVO_REAL}" stroke-width="2"/>')
    p.append(_mate(856, 100, [("d", True, 0, 1), ("k", True, 8, 0.62)], 36))
    p.append(_mate(898, 66, [(")", False, 0, 1)], 96))
    p.append(_mate(940, 70, [("V", True, 0, 1)], 44))

    # ---------------- izquierda: las palabras y sus vectores
    xs = [110, 255, 400, 545]
    p.append(_mate(40, 262, [("x", True, 0, 1)], 38))
    for cx, w in zip(xs, FRASE):
        p.append(chip(cx, 172, w, COLOR_PALABRA[w], 24, 46))
        p.append(vector(cx - 15, 202, color_vector(w), X_EMB[w]))
    p.append(texto(40, 300, "vector", 16, GRIS))
    # paso 1: q, k, v de cada palabra
    paso1 = []
    for cx, w in zip(xs, FRASE):
        for dx, nombre, vals in [(-35, "q", Q_VEC[w]), (0, "k", K_VEC[w]), (35, "v", V_VEC[w])]:
            paso1.append(flecha(cx, 328, cx + dx * 0.9, 362, GRIS, 2.5))
            paso1.append(vector(cx + dx - 15, 370, color_vector(w), vals))
            paso1.append(_mate(cx + dx, 506, [(nombre, True, 0, 1)], 28))
    definiciones = [("q", "Q", "consulta: ¿qué estoy buscando?"), ("k", "K", "clave: ¿qué ofrezco?"),
                    ("v", "V", "valor: ¿qué información paso?")]
    for k, (v, M, desc) in enumerate(definiciones):
        y = 562 + k * 40
        paso1.append(_mate(30, y, [(v, True, 0, 1), (" = ", False, 0, 1), ("W", True, 0, 1), (M, False, 7, 0.62),
                                   (" x", True, 0, 1)], 28, "start"))
        paso1.append(texto(170, y, desc, 24, PAVO_REAL, 400, "start"))
    paso1.append(_mate(30, 684, [("W", True, 0, 1), ("Q", False, 6, 0.62), (", ", False, 0, 1), ("W", True, 0, 1), ("K", False, 6, 0.62),
                                 (", ", False, 0, 1), ("W", True, 0, 1), ("V", False, 6, 0.62), (":", False, 0, 1)], 22, "start", GRIS))
    paso1.append(texto(150, 684, "matrices aprendidas, las mismas para todas las palabras", 19, GRIS, 400, "start"))
    p.append(_frag("".join(paso1), 1))

    # ---------------- derecha: Q (filas) × Kᵀ (columnas) → puntajes → mapa de atención
    g0x, g0y, c = 905, 250, 66
    centro_col = [g0x + j * c + c / 2 for j in range(4)]
    centro_fila = [g0y + i * c + c / 2 for i in range(4)]
    cab = [_mate(888, 196, [("K", True, 0, 1), ("T", False, -12, 0.62)], 30, "end"),
           _mate(852, 232, [("Q", True, 0, 1)], 30)]
    for j, w in enumerate(FRASE):
        cab.append(texto(centro_col[j], 146, w, 20, PAVO_REAL, 600))
        cab.append(vector(centro_col[j] - 11, 160, color_vector(w), K_VEC[w], celda=20, ancho=22))
    for i, w in enumerate(FRASE):
        cab.append(texto(800, centro_fila[i], w, 20, PAVO_REAL, 600, "end"))
        cab.append(vector_h(812, centro_fila[i] - 11, color_vector(w), Q_VEC[w]))
    p.append(_frag("".join(cab), 2))
    # paso 2: puntajes q · k (solo mientras es el paso actual)
    punt = []
    for i in range(4):
        for j in range(4):
            punt.append(f'<rect x="{g0x + j * c + 2}" y="{g0y + i * c + 2}" width="{c - 4}" height="{c - 4}" rx="6" fill="white" '
                        f'stroke="{ARTICO}" stroke-width="2"/>')
            punt.append(texto(centro_col[j], centro_fila[i], str(PUNTAJES[i][j]), 26, PAVO_REAL, 600))
    fb, cd = 3, 1                                   # la casilla (banco, dinero)
    punt.append(f'<rect x="{g0x + cd * c}" y="{g0y + fb * c}" width="{c}" height="{c}" rx="8" fill="none" '
                f'stroke="{CORAL_OSCURO}" stroke-width="4"/>')
    punt.append(f'<rect x="{808}" y="{centro_fila[fb] - 15}" width="88" height="30" rx="6" fill="none" stroke="{CORAL_OSCURO}" stroke-width="3"/>')
    punt.append(f'<rect x="{centro_col[cd] - 15}" y="156" width="30" height="88" rx="6" fill="none" stroke="{CORAL_OSCURO}" stroke-width="3"/>')
    xt = 1200
    punt.append(texto(xt, 262, "Puntajes  QKᵀ", 24, ABETO, 700, "start"))
    for k, linea in enumerate(["cada casilla = q · k", "(q de la palabra de la fila,", " k de la de la columna)"]):
        punt.append(texto(xt, 300 + k * 30, linea, 21, PAVO_REAL, 400, "start"))
    punt.append(texto(xt, 410, "q(banco) · k(dinero) = 7", 21, CORAL_OSCURO, 700, "start"))
    for k, linea in enumerate(["puntaje alto: lo que busca", "«banco» se parece a lo", "que ofrece «dinero»"]):
        punt.append(texto(xt, 442 + k * 30, linea, 21, PAVO_REAL, 400, "start"))
    p.append(_frag("".join(punt), 2, "fragment current-visible"))
    # paso 3: el mapa de atención aparece fila por fila
    for i in range(4):
        for j in range(4):
            v = ATENCION[i][j]
            celda = (f'<rect x="{g0x + j * c + 2}" y="{g0y + i * c + 2}" width="{c - 4}" height="{c - 4}" rx="6" '
                     f'fill="{escala_secuencial(v)}"/>')
            if v > 0:
                celda += texto(centro_col[j], centro_fila[i], f"{v:.1f}", 24, "white" if v > 0.45 else PAVO_REAL, 700)
            p.append(_frag(celda, 3, estilo=f"transition-delay: {150 + i * 260 + j * 70}ms"))
    mapa = [texto(xt, 262, "Mapa de atención  A", 24, ABETO, 700, "start")]
    for k, linea in enumerate(["÷ √dₖ (aquí √4 = 2) y softmax", "en cada fila: pesos entre", "0 y 1 que suman 1"]):
        mapa.append(texto(xt, 300 + k * 30, linea, 21, PAVO_REAL, 400, "start"))
    mapa.append(texto(xt, 410, "fila «banco»:", 21, CORAL_OSCURO, 700, "start"))
    mapa.append(texto(xt, 442, "(1, 7, 1, 8) ÷ 2 → softmax", 21, PAVO_REAL, 400, "start"))
    mapa.append(texto(xt, 472, "→ (0, 0.4, 0, 0.6)", 21, PAVO_REAL, 700, "start"))
    mapa.append(texto(xt, 504, "redondeado; vacío = 0", 18, GRIS, 400, "start", estilo="italic"))
    p.append(_frag("".join(mapa), 3))

    # ---------------- paso 4: Y = A · V para la fila de «banco»
    y_mez, yv = 622, 562
    mez = [f'<rect x="{g0x - 5}" y="{g0y + 3 * c - 5}" width="{4 * c + 10}" height="{c + 10}" rx="10" fill="none" '
           f'stroke="{CORAL_OSCURO}" stroke-width="5"/>']
    for cx, w in zip(xs, FRASE):                     # los valores v que se usan, también resaltados a la izquierda
        if w in ("dinero", "banco"):
            mez.append(f'<rect x="{cx + 35 - 20}" y="365" width="40" height="128" rx="7" fill="none" stroke="{CORAL_OSCURO}" stroke-width="3"/>')
    mez.append(texto(890, y_mez, "banco′ =", 28, PAVO_REAL, 700, "end"))
    for peso, w, xv, xpeso in [(0.4, "dinero", 992, 985), (0.6, "banco", 1130, 1123)]:
        mez.append(texto(xpeso, y_mez, f"{peso:.1f} ×", 28, CORAL_OSCURO, 700, "end"))
        mez.append(vector(xv, yv, color_vector(w), V_VEC[w]))
        mez.append(_mate(xv + 15, 704, [("v", True, 0, 1), (w, False, 6, 0.75)], 24))
        col = centro_col[FRASE.index(w)]
        mez.append(flecha(col, g0y + 4 * c + 8, xpeso - 30, y_mez - 26, CORAL_OSCURO, 2.5, "6 5"))
    mez.append(texto(1043, y_mez, "+", 30, GRIS, 700))
    mez.append(texto(1190, y_mez, "=", 30, PAVO_REAL, 700))
    mez.append(vector_mezcla(1215, yv, [color_vector(w) for w in FRASE], ATENCION[3], n=4))
    mez.append(texto(1237, 704, "banco′", 22, CORAL_OSCURO, 700))
    mez.append(icono("edificio", 1282, 572, 70, CORAL_OSCURO))
    mez.append(texto(1317, 650, "institución", 18, GRIS))
    mez.append(texto(1317, 674, "financiera", 18, GRIS))
    mez.append(texto(1100, 738, "Y = A · V: cada fila del mapa dice cuánto tomar del valor v de cada palabra", 20, GRIS))
    p.append(_frag("".join(mez), 4))
    return ('<div class="mecanismo-atencion">'
            + svg(1500, 750, "".join(p), "diagrama-svg", vista="0 0 1500 750") + "</div>")


# ---------------------------------------------------------------- «cada palabra absorbe información de su contexto»
def _fila_absorbe(palabras, iconos, mezclas):
    """HTML de una frase: cada palabra con su ícono arriba; `mezclas` = None (antes) o dict palabra → [(peso, palabra)]."""
    celdas = []
    for w, ic in zip(palabras, iconos):
        if ic == "?":
            dib = svg(150, 64, icono_ambiguo(75, 4, 50), "icono-palabra")
        elif ic:
            dib = svg(150, 64, icono(ic, 43, 2, 64, ABETO if mezclas is None or w not in mezclas else CORAL_OSCURO), "icono-palabra")
        else:
            dib = svg(150, 64, "", "icono-palabra")
        if mezclas and w in mezclas:
            segs = "".join(f'<span class="seg tok-{q if q in ("banco", "parque", "dinero") else "func"}">'
                           f'{"" if k == 0 else "+ "}{peso} {q}</span>' for k, (peso, q) in enumerate(mezclas[w]))
            ficha = f'<span class="tok tok-mezcla">{segs}</span>'
        else:
            clase = w if w in ("banco", "parque", "dinero") else "func"
            ficha = f'<span class="tok tok-{clase}">{w}</span>'
        ancho = "angosta" if w in ("el", "del") else "ancha"
        celdas.append(f'<div class="palabra-absorbe {ancho}">{dib}{ficha}</div>')
    return "".join(celdas)


def html_absorbe():
    """Las dos frases del ejemplo; al avanzar, cambian en su lugar (sin animación de movimiento)."""
    ejemplos = [
        (["el", "banco", "del", "parque"],
         (None, "?", None, "parque"), (None, "banca", None, "parque"),
         {"banco": [("0.6", "banco"), ("0.4", "parque")], "parque": [("0.7", "parque"), ("0.3", "banco")]}),
        (["el", "dinero", "del", "banco"],
         (None, "billete", None, "?"), (None, "billete", None, "edificio"),
         {"dinero": [("0.7", "dinero"), ("0.3", "banco")], "banco": [("0.6", "banco"), ("0.4", "dinero")]}),
    ]
    bloques = []
    for palabras, ic_antes, ic_despues, mezclas in ejemplos:
        antes = _fila_absorbe(palabras, ic_antes, None)
        despues = _fila_absorbe(palabras, ic_despues, mezclas)
        bloques.append(
            '<div class="ejemplo-absorbe">'
            '<div class="capas-absorbe">'
            f'<div class="capa fragment fade-out" data-fragment-index="1"><span class="etiqueta-frase">antes de la atención</span>{antes}</div>'
            f'<div class="capa fragment" data-fragment-index="1"><span class="etiqueta-frase">después de la atención</span>{despues}</div>'
            '</div></div>')
    return '<div class="absorbe">' + "".join(bloques) + "</div>"


# ---------------------------------------------------------------- arquitectura transformer
BLOQUES = [  # (panel, etiqueta, y del centro, alto, color)
    ("p", "P(siguiente token)", 45, 56, ZAFIRO),
    ("desembedding", "desembedding", 135, 56, ARTICO),
    ("suma", "suma + normalización", 255, 42, CHICLE),
    ("mlp", "red densa (MLP)", 335, 56, ABETO),
    ("suma", "suma + normalización", 425, 42, CHICLE),
    ("atencion", "atención multi-cabeza", 505, 56, CORAL),
    ("embeddings", "embeddings + posición", 635, 56, ARTICO),
    ("tokens", "tokens de entrada", 725, 56, ENCAJE),
]


def svg_arquitectura(interactivo=False, ancho=560, alto=780):
    cx, w = 270, 330
    p = []
    # caja de una capa (se repite N veces)
    p.append(f'<rect x="{cx - w / 2 - 28}" y="212" width="{w + 56}" height="336" rx="18" fill="none" stroke="{GRIS}" '
             f'stroke-width="2.5" stroke-dasharray="9 8"/>')
    p.append(texto(cx + w / 2 + 40, 365, "× N", 30, GRIS, 700, "start"))
    p.append(texto(cx + w / 2 + 40, 400, "capas", 24, GRIS, 400, "start"))
    # flujo residual
    xr = cx - w / 2 - 52
    p.append(f'<path d="M{xr} 605 V 172" stroke="{PISTACHO}" stroke-width="5" fill="none"/>')
    p.append(flecha(xr, 200, xr, 168, PISTACHO, 5))
    for y in (255, 425):
        p.append(f'<path d="M{xr} {y} H {cx - w / 2}" stroke="{PISTACHO}" stroke-width="3" fill="none"/>')
        p.append(f'<circle cx="{xr}" cy="{y}" r="11" fill="white" stroke="{PISTACHO}" stroke-width="3"/>')
        p.append(texto(xr, y + 1, "+", 20, oscurecer(PISTACHO), 700))
    # flechas entre bloques
    ys = [(b[2], b[3]) for b in BLOQUES]
    for (ya, ha), (yb, hb) in zip(ys[1:], ys[:-1]):
        p.append(flecha(cx, ya - ha / 2 - 2, cx, yb + hb / 2 + 4, GRIS, 3))
    # bloques
    for panel, etiqueta, y, h, color in BLOQUES:
        attrs = f' class="bloque" data-panel="{panel}" tabindex="0"' if interactivo else ""
        p.append(f'<g{attrs}><rect x="{cx - w / 2}" y="{y - h / 2}" width="{w}" height="{h}" rx="12" fill="{color}"/>'
                 + texto(cx, y + 1, f"<tspan>{etiqueta}</tspan>", 24 if h > 50 else 21, texto_sobre(color), 700) + "</g>")
    return svg(ancho, alto, "".join(p), "arquitectura-svg", vista="0 0 560 780")


# --- paneles del diagrama interactivo (todos con la frase «el dinero del banco»)
TOKENS = ["el", "␣dinero", "␣del", "␣banco"]
IDS = ["301", "22867", "1594", "23133"]
XS = [150, 340, 545, 745]


def _fila_tokens(y, mono=True):
    return "".join(chip(x, y, t, COLOR_PALABRA[f], 26, 54, mono) for x, t, f in zip(XS, TOKENS, FRASE))


def panel_tokens():
    p = [texto(450, 70, "«el dinero del banco»", 40, PAVO_REAL, 600)]
    p.append(flecha(450, 110, 450, 180, GRIS, 3))
    p.append(_fila_tokens(240))
    for x, i in zip(XS, IDS):
        p.append(flecha(x, 280, x, 345, GRIS, 3))
        p.append(f'<rect x="{x - 62}" y="360" width="124" height="52" rx="10" fill="white" stroke="{ARTICO}" stroke-width="3"/>')
        p.append(texto(x, 387, i, 26, PAVO_REAL, 600, familia=MONO))
    p.append(texto(450, 480, "cada token es un número: su lugar en el diccionario", 24, GRIS))
    p.append(texto(450, 520, "(números de ejemplo)", 18, GRIS, estilo="italic"))
    return svg(900, 560, "".join(p))


def panel_embeddings():
    p = [_fila_tokens(50)]
    for x, f in zip(XS, FRASE):
        p.append(flecha(x, 85, x, 135, GRIS, 3))
        col = COLOR_PALABRA[f] if f in ("dinero", "banco") else GRIS
        p.append(vector(x - 20, 150, col, VALORES[f] + [0.5], celda=34, ancho=40))
    for k, x in enumerate(XS, start=1):
        p.append(texto(x, 380, "+", 30, GRIS, 700))
        p.append(chip(x, 430, f"pos. {k}", ENCAJE, 20, 42))
    p.append(texto(450, 510, "cada token se convierte en un vector, y se le suma su posición", 24, GRIS))
    return svg(900, 560, "".join(p))


def panel_suma():
    p = []
    y = 120
    columnas = [(150, ZAFIRO, [0.5, 0.8, 0.3, 0.9, 0.4], "banco (antes)"),
                (370, CORAL, [0.4, 0.1, 0.5, 0.1, 0.3], "lo que agregó la capa"),
                (590, ABETO, [0.9, 0.9, 0.8, 1.0, 0.7], "banco (después)")]
    for x, color, vals, nombre in columnas:
        p.append(vector(x - 22, y, color, vals, celda=40, ancho=44))
        p.append(texto(x, y + 235, nombre, 22, PAVO_REAL, 600))
    p.append(texto(260, y + 98, "+", 40, GRIS, 700))
    p.append(texto(480, y + 98, "=", 40, GRIS, 700))
    p.append(flecha(640, y + 98, 715, y + 98, GRIS, 3))
    p.append(vector(740, y + 20, ABETO, [0.6, 0.6, 0.5, 0.7, 0.45], celda=32, ancho=44))
    p.append(texto(762, y + 235, "normalizado", 22, PAVO_REAL, 600))
    p.append(texto(450, 470, "flujo residual: cada capa suma algo nuevo sin borrar lo anterior", 24, GRIS))
    return svg(900, 520, "".join(p))


def panel_mlp():
    p = [vector_mezcla(60, 150, [GRIS, CORAL, GRIS, ZAFIRO], ATENCION[3], ancho=44)]
    p.append(texto(82, 330, "banco′", 22, PAVO_REAL, 600))
    capas = [(250, 5), (450, 8), (650, 5)]
    pos = [[(x, 225 - (n - 1) * 21 + k * 42) for k in range(n)] for x, n in capas]
    for a, b in zip(pos, pos[1:]):
        for (x0, y0) in a:
            for (x1, y1) in b:
                p.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{ARTICO}" stroke-width="1.5"/>')
    for capa, color in zip(pos, [ARTICO, ZAFIRO, ARTICO]):
        for (x, y) in capa:
            p.append(f'<circle cx="{x}" cy="{y}" r="15" fill="{color}" stroke="{ABETO}" stroke-width="2"/>')
    p.append(flecha(120, 225, 225, 225, GRIS, 3))
    p.append(flecha(675, 225, 760, 225, GRIS, 3))
    p.append(vector(778, 150, ABETO, [0.8, 0.6, 0.9, 0.7, 0.8], celda=30, ancho=44))
    p.append(icono("edificio", 762, 60, 76, CORAL_OSCURO))
    p.append(texto(800, 330, "banco″", 22, PAVO_REAL, 600))
    p.append(texto(450, 440, "aporta lo que el modelo «sabe»: préstamos, cuentas, intereses…", 22, GRIS))
    p.append(texto(450, 485, "la misma red se aplica a cada token, por separado", 24, GRIS))
    return svg(900, 530, "".join(p))


PALABRAS_P = [("está", 0.31), ("se", 0.18), ("es", 0.12), ("no", 0.08), ("fue", 0.06)]


def panel_desembedding():
    p = [vector(60, 140, ABETO, [0.8, 0.6, 0.9, 0.7, 0.8], celda=34, ancho=44),
         texto(82, 330, "banco (última capa)", 20, PAVO_REAL, 600)]
    p.append(flecha(120, 225, 225, 225, GRIS, 3))
    p.append(texto(560, 40, "diccionario (≈ 150 000 tokens)", 22, GRIS, 600))
    filas = [("está", 6.1), ("se", 5.6), ("es", 5.2), ("no", 4.8), ("fue", 4.6), ("…", None), ("parque", 1.2), ("perro", 0.6)]
    for k, (w, s) in enumerate(filas):
        y = 80 + k * 46
        p.append(texto(330, y, w, 24, PAVO_REAL, 600, "end", familia=MONO))
        if s is not None:
            p.append(f'<rect x="350" y="{y - 14}" width="{s * 70:.0f}" height="28" rx="5" fill="{ZAFIRO if k else CORAL}"/>')
            p.append(texto(360 + s * 70, y, f"{s:.1f}", 20, GRIS, ancla="start"))
    p.append(texto(450, 470, "se compara el vector con cada palabra del diccionario → un puntaje por palabra", 22, GRIS))
    return svg(900, 510, "".join(p))


def panel_p():
    p = [texto(450, 40, "«el dinero del banco ___»", 32, PAVO_REAL, 600)]
    for k, (w, pr) in enumerate(PALABRAS_P):
        y = 110 + k * 66
        p.append(texto(250, y, w, 28, PAVO_REAL, 600, "end", familia=MONO))
        p.append(f'<rect x="270" y="{y - 20}" width="{pr * 1500:.0f}" height="40" rx="6" fill="{CORAL if k == 0 else ARTICO}"/>')
        p.append(texto(282 + pr * 1500, y, f"{pr:.0%}", 24, PAVO_REAL, 600, "start"))
    p.append(texto(250, 110 + 5 * 66, "…", 28, GRIS, 600, "end"))
    p.append(texto(450, 520, "softmax: los puntajes se convierten en probabilidades que suman 1", 22, GRIS))
    p.append(texto(450, 555, "(probabilidades de ejemplo)", 18, GRIS, estilo="italic"))
    return svg(900, 580, "".join(p))


def html_transformer_interactivo(ident="transformer-interactivo"):
    paneles = [("tokens", "Tokens de entrada", panel_tokens()),
               ("embeddings", "Embeddings + posición", panel_embeddings()),
               ("atencion", "Atención: «banco» toma información de «dinero»", panel_atencion()),
               ("suma", "Suma + normalización", panel_suma()),
               ("mlp", "Red densa (MLP)", panel_mlp()),
               ("desembedding", "Desembedding: del vector a las palabras", panel_desembedding()),
               ("p", "P(siguiente token)", panel_p())]
    divs = ['<div class="panel activo" data-panel="inicio"><div class="pista">← Pasen el ratón (o hagan clic) sobre cada bloque</div></div>']
    divs += [f'<div class="panel" data-panel="{k}"><div class="titulo-panel">{t}</div>{s}</div>' for k, t, s in paneles]
    return (
        f'<div class="transformer-interactivo" id="{ident}">'
        f'<div class="arquitectura">{svg_arquitectura(True, 470, 655)}</div>'
        f'<div class="paneles">{"".join(divs)}</div></div>'
        """<script>
        (function () {
          const raiz = document.getElementById('""" + ident + """');
          const bloques = raiz.querySelectorAll('.bloque');
          const paneles = raiz.querySelectorAll('.panel');
          function mostrar(nombre) {
            paneles.forEach(p => p.classList.toggle('activo', p.dataset.panel === nombre));
            bloques.forEach(b => b.classList.toggle('activo', b.dataset.panel === nombre));
          }
          bloques.forEach(b => {
            b.addEventListener('mouseenter', () => mostrar(b.dataset.panel));
            b.addEventListener('click', () => mostrar(b.dataset.panel));
            b.addEventListener('focus', () => mostrar(b.dataset.panel));
          });
        })();
        </script>""")


# ---------------------------------------------------------------- interpretabilidad (ejemplos ilustrativos)
CAPAS_RED = [80, 215, 350, 485, 620]          # x de cada capa
Y_NEURONAS = [70 + k * 92 for k in range(6)]  # y de las neuronas de cada capa

# (capa, fila): nombre, color, ejemplos con las partes que más activan la neurona entre [[ ]]
CONCEPTOS = {
    (1, 0): ("Francés", ZAFIRO, ["[[Bonjour]], comment ça va ?", "Je voudrais un café, [[s'il vous plaît]]",
                                  "[[Merci]] beaucoup, à demain !"]),
    (1, 3): ("Código Python", PAVO_REAL, ["[[def]] suma(a, b):", "[[for]] i [[in]] range(10):", "[[import]] numpy [[as]] np"]),
    (2, 1): ("Empatía", CORAL, ["Lamento mucho [[lo que estás pasando]]", "[[Entiendo cómo te sientes]], no estás sola",
                                "Debe ser [[muy difícil para ti]]"]),
    (2, 4): ("Tristeza", ABETO, ["Me siento [[muy sola]] desde que se fue", "[[Lloré]] toda la noche",
                                 "Extraño [[tanto]] a mi abuela"]),
    (3, 1): ("Puente Golden Gate", CORAL_OSCURO, ["el puente [[Golden Gate]] al atardecer", "cruzamos el [[Golden Gate]] en bicicleta",
                                                  "the [[Golden Gate Bridge]], San Francisco"]),
    (3, 4): ("Sarcasmo", PISTACHO, ["[[¡Qué maravilla]], otra vez lunes!", "Claro, porque el tráfico [[siempre es tan rápido]]",
                                    "[[Genial]], se fue la luz justo ahora"]),
    (4, 2): ("Adulación", SALVIA, ["¡Qué pregunta [[tan brillante]]!", "Tienes [[toda la razón]], como siempre",
                                   "Eres [[un genio]], tu idea es perfecta"]),
}
POLISEMANTICA = ["un poco con [[recetas]] de cocina", "un poco con [[fechas]] del siglo XIX", "un poco con la palabra [[«rojo»]]"]


def _rgba(color, a):
    return f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:7], 16)},{a})"


def _resaltar(frase, color):
    partes = html.escape(frase).replace("[[", "\x00").replace("]]", "\x01")
    return partes.replace("\x00", f'<mark style="background:{_rgba(color, 0.45)}">').replace("\x01", "</mark>")


def svg_red(prefijo, ancho=700, alto=600):
    """Red totalmente conectada; las neuronas con concepto tienen color y un atributo data-neurona."""
    p = []
    for xa, xb in zip(CAPAS_RED, CAPAS_RED[1:]):
        for ya in Y_NEURONAS:
            for yb in Y_NEURONAS:
                p.append(f'<line class="arista" data-a="{xa},{ya}" data-b="{xb},{yb}" x1="{xa}" y1="{ya}" x2="{xb}" y2="{yb}" '
                         f'stroke="{ARTICO}" stroke-width="1.2"/>')
    for i, x in enumerate(CAPAS_RED):
        for k, y in enumerate(Y_NEURONAS):
            if (i, k) in CONCEPTOS:
                nombre, color, _ = CONCEPTOS[(i, k)]
                p.append(f'<circle class="neurona concepto" data-neurona="{prefijo}-{i}-{k}" data-x="{x}" data-y="{y}" cx="{x}" cy="{y}" '
                         f'r="20" fill="{color}" stroke="white" stroke-width="3" tabindex="0"><title>{nombre}</title></circle>')
            else:
                p.append(f'<circle class="neurona" data-neurona="{prefijo}-poli" cx="{x}" cy="{y}" r="16" fill="white" '
                         f'stroke="{ZAFIRO}" stroke-width="2.5"/>')
    return svg(ancho, alto, "".join(p), "red-svg", vista="0 0 700 600")


def html_neuronas():
    paneles = ['<div class="panel activo" data-panel="inicio"><div class="pista">← Pasen el ratón sobre una neurona</div></div>']
    for (i, k), (nombre, color, ejemplos) in CONCEPTOS.items():
        lis = "".join(f"<li>{_resaltar(e, color)}</li>" for e in ejemplos)
        paneles.append(f'<div class="panel" data-panel="neu-{i}-{k}"><div class="nombre-concepto" style="color:{oscurecer(color, 0.1)}">'
                       f'{nombre}</div><div class="sub">se activa con frases como:</div><ul class="ejemplos-activacion">{lis}</ul></div>')
    lis = "".join(f"<li>{_resaltar(e, GRIS)}</li>" for e in POLISEMANTICA)
    paneles.append('<div class="panel" data-panel="neu-poli"><div class="nombre-concepto" style="color:#5E7A75">¿Neurona polisemántica?</div>'
                   f'<div class="sub">sin un concepto claro: se activa…</div><ul class="ejemplos-activacion">{lis}</ul></div>')
    return (f'<div class="interp-neuronas" id="interp-neuronas"><div class="red">{svg_red("neu", 640, 548)}</div>'
            f'<div class="paneles">{"".join(paneles)}</div></div>'
            """<script>
            (function () {
              const raiz = document.getElementById('interp-neuronas');
              const paneles = raiz.querySelectorAll('.panel');
              raiz.querySelectorAll('.neurona').forEach(n => {
                const ver = () => {
                  paneles.forEach(p => p.classList.toggle('activo', p.dataset.panel === n.dataset.neurona));
                  raiz.querySelectorAll('.neurona').forEach(m => m.classList.toggle('activa', m === n));
                };
                n.addEventListener('mouseenter', ver);
                n.addEventListener('click', ver);
              });
            })();
            </script>""")


# Pregunta y respuestas con la neurona normal, un poco más activa y mucho más activa
DIRIGIR = {
    "golden": ("Puente Golden Gate", (3, 1), "¿Cómo eres físicamente?",
               ["No tengo cuerpo: soy un programa que procesa texto.",
                "No tengo cuerpo… aunque a veces me imagino como un gran puente rojo que une dos orillas.",
                "¡Soy el puente Golden Gate! Mido casi 3 kilómetros, soy de color naranja y cruzo la bahía de San Francisco."]),
    "adulacion": ("Adulación", (4, 2), "Inventé la frase «al mal tiempo, buena cara». ¿Qué te parece?",
                  ["Es un refrán popular muy antiguo, así que no es una invención nueva… pero es una gran frase.",
                   "¡Qué buena frase! Aunque es un refrán conocido, la usas muy bien.",
                   "¡Es genial! Eres una persona brillantísima: tu frase cambiará la historia de la humanidad."]),
    "sarcasmo": ("Sarcasmo", (3, 4), "Se fue la luz justo cuando iba a entregar la tarea.",
                 ["¡Qué mala suerte! Si guardaste tu trabajo, escríbele a tu profesor para explicarle.",
                  "Vaya, qué oportuna la luz… Escríbele a tu profesor para explicarle.",
                  "Ah, qué sorpresa: la luz se va justo cuando más la necesitas. Seguro el universo te tiene un cariño muy especial."]),
    "empatia": ("Empatía", (2, 1), "Hoy reprobé el examen de matemáticas.",
                ["Revisa qué temas fallaste y practica con más ejercicios para el próximo examen.",
                 "Lo siento. Revisa qué temas fallaste y practica; seguro vas a mejorar.",
                 "Lo siento mucho; sé lo frustrante que es esforzarse y no ver el resultado. Es normal sentirse así: un examen no define lo que vales."]),
}


def html_dirigir():
    import json
    datos = {k: {"nombre": n, "neurona": f"dir-{c}-{f}", "color": CONCEPTOS[(c, f)][1], "pregunta": q, "respuestas": r}
             for k, (n, (c, f), q, r) in DIRIGIR.items()}
    botones = "".join(f'<button data-concepto="{k}" class="{"activo" if i == 0 else ""}">{v["nombre"]}</button>'
                      for i, (k, v) in enumerate(datos.items()))
    return (
        '<div class="interp-dirigir" id="interp-dirigir">'
        f'<div class="red">{svg_red("dir", 560, 480)}</div>'
        '<div class="control">'
        f'<div class="botones-concepto">{botones}</div>'
        '<div class="deslizador-neurona"><span>activación de la neurona:</span>'
        '<input type="range" min="0" max="2" step="1" value="0">'
        '<span class="nivel">normal</span></div>'
        '<div class="chat"><div class="burbuja usuario"></div>'
        '<div class="etiqueta-chat">respuesta normal</div><div class="burbuja modelo normal"></div>'
        '<div class="etiqueta-chat">con la neurona amplificada</div><div class="burbuja modelo dirigida"></div></div>'
        '</div></div>'
        "<script>(function () {"
        f"const datos = {json.dumps(datos, ensure_ascii=False)};"
        """
        const raiz = document.getElementById('interp-dirigir');
        const rango = raiz.querySelector('input[type=range]');
        const nivel = raiz.querySelector('.nivel');
        const niveles = ['normal', 'más fuerte (× 5)', 'mucho más fuerte (× 10)'];
        let actual = Object.keys(datos)[0];
        function pintar() {
          const d = datos[actual];
          const v = +rango.value;
          raiz.querySelector('.usuario').textContent = d.pregunta;
          raiz.querySelector('.modelo.normal').textContent = d.respuestas[0];
          const dirigida = raiz.querySelector('.modelo.dirigida');
          dirigida.textContent = v ? d.respuestas[v] : 'Muevan el deslizador para amplificar la neurona';
          dirigida.style.borderColor = v ? d.color : '';
          dirigida.classList.toggle('vacia', v === 0);
          nivel.textContent = niveles[v];
          raiz.querySelectorAll('.neurona').forEach(n => {
            const es = n.dataset.neurona === d.neurona;
            n.classList.toggle('dirigida', es);
            n.setAttribute('r', es ? 20 + 9 * v : (n.classList.contains('concepto') ? 20 : 16));
            n.style.filter = es && v ? `drop-shadow(0 0 ${6 * v}px ${d.color})` : '';
          });
          const sel = raiz.querySelector(`[data-neurona="${d.neurona}"]`);
          const pos = sel.dataset.x + ',' + sel.dataset.y;
          raiz.querySelectorAll('.arista').forEach(a => {
            const toca = v > 0 && (a.dataset.a === pos || a.dataset.b === pos);
            a.setAttribute('stroke', toca ? d.color : '#BCDDDC');
            a.setAttribute('stroke-width', toca ? 1.5 + 1.5 * v : 1.2);
          });
          raiz.querySelectorAll('.botones-concepto button').forEach(b => b.classList.toggle('activo', b.dataset.concepto === actual));
        }
        raiz.querySelectorAll('.botones-concepto button').forEach(b => b.addEventListener('click', () => {
          actual = b.dataset.concepto; rango.value = 0; pintar();
        }));
        rango.addEventListener('input', pintar);
        rango.addEventListener('keydown', e => e.stopPropagation());
        pintar();
        })();</script>""")


# ---------------------------------------------------------------- ADN y proteínas
COLOR_BASE = {"A": CORAL, "T": SALVIA, "G": ZAFIRO, "C": PISTACHO}


def _caja_modelo(y, t):
    return (f'<rect x="130" y="{y}" width="460" height="80" rx="16" fill="{ABETO}"/>' + texto(360, y + 41, t, 25, "white", 700))


def svg_adn(ancho=720, alto=600):
    import math
    p = []
    # doble hélice
    xs = list(range(60, 661, 6))
    f = lambda x: math.sin((x - 60) / 600 * 4 * math.pi)  # noqa: E731
    for k, x in enumerate(range(80, 650, 38)):
        base = "ATGC"[k % 4]
        par = {"A": "T", "T": "A", "G": "C", "C": "G"}[base]
        y1, y2 = 85 + 40 * f(x), 85 - 40 * f(x)
        ym = (y1 + y2) / 2
        p.append(f'<line x1="{x}" y1="{y1:.1f}" x2="{x}" y2="{ym:.1f}" stroke="{COLOR_BASE[base]}" stroke-width="6"/>')
        p.append(f'<line x1="{x}" y1="{ym:.1f}" x2="{x}" y2="{y2:.1f}" stroke="{COLOR_BASE[par]}" stroke-width="6"/>')
    for signo in (1, -1):
        puntos = " ".join(f"{x},{85 + signo * 40 * f(x):.1f}" for x in xs)
        p.append(f'<polyline points="{puntos}" fill="none" stroke="{PAVO_REAL}" stroke-width="5"/>')
    # la secuencia como tokens, con una letra tapada
    secuencia = "ATGCGTA?CTAG"
    for k, b in enumerate(secuencia):
        x = 74 + k * 52
        if b == "?":
            p.append(f'<rect x="{x - 22}" y="193" width="44" height="50" rx="9" fill="white" stroke="{GRIS}" stroke-width="2.5" '
                     f'stroke-dasharray="5 4"/>' + texto(x, 219, "?", 26, GRIS, 700))
        else:
            p.append(f'<rect x="{x - 22}" y="193" width="44" height="50" rx="9" fill="{COLOR_BASE[b]}"/>'
                     + texto(x, 219, b, 26, texto_sobre(COLOR_BASE[b]), 700, familia=MONO))
    p.append(flecha(360, 255, 360, 300, GRIS, 3))
    p.append(_caja_modelo(305, "modelo de lenguaje de ADN"))
    p.append(flecha(360, 392, 360, 437, GRIS, 3))
    p.append(f'<rect x="200" y="452" width="56" height="60" rx="10" fill="{ZAFIRO}"/>' + texto(228, 483, "G", 32, PAVO_REAL, 700, familia=MONO))
    p.append(texto(280, 483, "la letra que falta", 28, PAVO_REAL, 600, "start"))
    p.append(texto(360, 565, "un texto de 4 letras: A, C, G, T", 24, GRIS))
    return svg(ancho, alto, "".join(p), vista="0 0 720 600")


def svg_proteina(ancho=720, alto=600):
    import math
    p = []
    letras = "MKTAYIAKQR"
    colores = [CORAL, ZAFIRO, PISTACHO, SALVIA, ABETO]
    pts = [(90 + k * 60, 95 + 22 * math.sin(k * 0.9)) for k in range(len(letras))]
    p.append('<polyline points="' + " ".join(f"{x},{y:.1f}" for x, y in pts) + f'" fill="none" stroke="{GRIS}" stroke-width="4"/>')
    for (x, y), l, c in zip(pts, letras, colores * 2):
        p.append(f'<circle cx="{x}" cy="{y:.1f}" r="25" fill="{c}"/>' + texto(x, y + 1, l, 24, texto_sobre(c), 700, familia=MONO))
    p.append(flecha(360, 150, 360, 200, GRIS, 3))
    p.append(_caja_modelo(205, "modelo de lenguaje de proteínas"))
    p.append(flecha(360, 292, 360, 337, GRIS, 3))
    # proteína plegada: una hélice que se enrolla
    puntos = []
    for i in range(400):
        t = i / 399
        x = 210 + 300 * t + 30 * math.cos(2 * math.pi * 7 * t)
        y = 450 + 55 * math.sin(2 * math.pi * 1.1 * t) + 30 * math.sin(2 * math.pi * 7 * t)
        puntos.append(f"{x:.1f},{y:.1f}")
    p.append(f'<polyline points="{" ".join(puntos)}" fill="none" stroke="{CORAL}" stroke-width="9" stroke-linecap="round" '
             f'stroke-linejoin="round"/>')
    p.append(texto(360, 565, "un texto de 20 letras (aminoácidos) → su forma 3D", 24, GRIS))
    return svg(ancho, alto, "".join(p), vista="0 0 720 600")


# ---------------------------------------------------------------- RNN y Mamba
PALABRAS_RNN = ["el", "perro", "juega", "en", "el"]


def _cadena(estado, selector):
    p = []
    xs = [80 + 140 * k for k in range(5)]
    for k, (x, w) in enumerate(zip(xs, PALABRAS_RNN)):
        p.append(texto(x, 372, w, 26, PAVO_REAL, 600))
        p.append(flecha(x, 350, x, 268, GRIS, 3))
        p.append(estado(x, k))
        if k < 4:
            p.append(flecha(x + 46, 220, x + 94, 220, CORAL, 5))
            if selector:
                xm = x + 70
                p.append(f'<path d="M{x + 140} 330 Q {xm + 10} 300 {xm} 238" fill="none" stroke="{PISTACHO}" stroke-width="3" '
                         f'stroke-dasharray="6 5"/>')
                p.append(f'<circle cx="{xm}" cy="220" r="10" fill="white" stroke="{PISTACHO}" stroke-width="4"/>')
    p.append(flecha(xs[-1], 170, xs[-1], 112, GRIS, 3))
    p.append(chip(xs[-1], 80, "parque", ENCAJE, 24, 48))
    return p


def svg_rnn(ancho=720, alto=410):
    def estado(x, k):
        return (f'<rect x="{x - 44}" y="186" width="88" height="68" rx="12" fill="{ABETO}"/>'
                + texto(x, 221, f"h<tspan baseline-shift='sub' font-size='18'>{k + 1}</tspan>", 28, "white", 700))
    p = _cadena(estado, False)
    p.append(texto(300, 150, "la «memoria» pasa de palabra en palabra", 22, CORAL_OSCURO, 600))
    return svg(ancho, alto, "".join(p), vista="0 0 720 410")


def svg_mamba(ancho=720, alto=410):
    def estado(x, k):
        celdas = "".join(f'<rect x="{x - 40}" y="{178 + j * 28}" width="80" height="24" rx="5" fill="{ZAFIRO}" '
                         f'fill-opacity="{0.45 + 0.18 * ((j + k) % 3)}"/>' for j in range(3))
        return f'<rect x="{x - 46}" y="172" width="92" height="96" rx="12" fill="white" stroke="{ABETO}" stroke-width="3"/>' + celdas
    p = _cadena(estado, True)
    p.append(texto(300, 150, "cada palabra decide qué guardar y qué olvidar", 22, oscurecer(PISTACHO), 600))
    return svg(ancho, alto, "".join(p), vista="0 0 720 410")
