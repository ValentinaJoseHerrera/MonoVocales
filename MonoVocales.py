import cv2
import numpy as np
import mediapipe as mp
import json
import math
import time
import os
from collections import deque
from seleccionar_mano import SelectorMano

# CARGA DE DATOS

with open("datos_vocales.json", "r", encoding="utf-8") as archivo:
    datos = json.load(archivo)

archivo_distancia = "datos_distancia.json"
ancho_referencia_px = None
distancia_referencia_cm = 70.0
distancia_maxima_cm = 70.0

if os.path.exists(archivo_distancia):
    try:
        with open(archivo_distancia, "r", encoding="utf-8") as archivo:
            calibracion = json.load(archivo)

        ancho_referencia_px = float(calibracion["ancho_referencia_px"])
        # Compatibilidad con el archivo anterior: antes se guardaba
        # distancia_maxima_cm como distancia de referencia.
        distancia_referencia_cm = float(
            calibracion.get(
                "distancia_referencia_cm",
                calibracion.get("distancia_maxima_cm", 70)
            )
        )
        distancia_maxima_cm = float(
            calibracion.get("limite_lectura_cm", 70)
        )

        if ancho_referencia_px <= 0 or distancia_referencia_cm <= 0:
            ancho_referencia_px = None
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        ancho_referencia_px = None

# ------------------------------------------------------------
# MEDIAPIPE
# ------------------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


# Conexiones anatomicas oficiales del modelo de 21 puntos de MediaPipe.
CONEXIONES_MANO = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
)

COLORES_DEDOS = {
    4: (0, 180, 255),    # pulgar
    8: (0, 220, 0),      # indice
    12: (255, 180, 0),   # medio
    16: (255, 0, 180),   # anular
    20: (180, 80, 255),  # menique
}

PUNTAS_DEDOS = (
    ("Pulgar", 4),
    ("Indice", 8),
    ("Medio", 12),
    ("Anular", 16),
    ("Menique", 20),
)


def dibujar_esqueleto_mano(frame, landmarks):
    """Dibuja los 21 puntos y sus conexiones sin mezclar dedos."""
    alto, ancho = frame.shape[:2]
    puntos_px = [
        (int(p.x * ancho), int(p.y * alto))
        for p in landmarks
    ]

    # Palma y dedos: cada segmento se dibuja entre sus indices reales.
    for inicio, fin in CONEXIONES_MANO:
        color = (210, 220, 230)
        for punta, color_dedo in COLORES_DEDOS.items():
            if fin <= punta and inicio >= (0 if punta == 4 else
                                           0 if punta == 8 else
                                           5 if punta == 12 else
                                           9 if punta == 16 else 13):
                color = color_dedo
                break
        cv2.line(frame, puntos_px[inicio], puntos_px[fin], color, 2, cv2.LINE_AA)

    # Los nudillos y las puntas se resaltan con circulos de distinto tamano.
    for i, punto in enumerate(puntos_px):
        radio = 5 if i in (0, 4, 8, 12, 16, 20) else 3
        cv2.circle(frame, punto, radio, (30, 245, 120), -1, cv2.LINE_AA)
        cv2.circle(frame, punto, radio + 1, (20, 35, 25), 1, cv2.LINE_AA)


def normalizar_puntos(puntos):
    origen = puntos[0]
    normalizados = []

    for punto in puntos:
        x = punto[0] - origen[0]
        y = punto[1] - origen[1]
        z = punto[2] - origen[2]
        normalizados.append([x, y, z])

    distancia = 0
    for punto in normalizados:
        d = math.sqrt(punto[0] ** 2 + punto[1] ** 2 + punto[2] ** 2)
        if d > distancia:
            distancia = d

    if distancia == 0:
        return normalizados

    for punto in normalizados:
        punto[0] /= distancia
        punto[1] /= distancia
        punto[2] /= distancia

    return normalizados


def distancia_pose(actual, muestra):
    suma = 0
    for i in range(21):
        dx = actual[i][0] - muestra[i][0]
        dy = actual[i][1] - muestra[i][1]
        dz = actual[i][2] - muestra[i][2]
        suma += math.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    return suma / 21


def esqueleto_valido(puntos):
    """Comprueba que los 21 landmarks formen una mano completa y coherente."""
    if len(puntos) != 21:
        return False
    for x, y, z in puntos:
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return False
        if x < -0.08 or x > 1.08 or y < -0.08 or y > 1.08 or abs(z) > 1.0:
            return False
    escala = math.dist(puntos[0][:2], puntos[9][:2])
    if escala < 0.025:
        return False
    # Cada segmento anatomico debe tener una longitud plausible respecto
    # al tamaño de la palma. Esto descarta puntos aislados o mal reconstruidos.
    for inicio, fin in CONEXIONES_MANO:
        longitud = math.dist(puntos[inicio][:2], puntos[fin][:2])
        proporcion = longitud / escala
        if proporcion < 0.008 or proporcion > 1.35:
            return False
    return True


def reconocer_vocal(puntos):
    """Solo devuelve una vocal cuando la pose coincide claramente con una clase."""
    mejores = {}
    for vocal, muestras in datos.items():
        if not muestras:
            continue
        distancias = sorted(distancia_pose(puntos, muestra) for muestra in muestras)
        cantidad = min(3, len(distancias))
        mejores[vocal] = sum(distancias[:cantidad]) / cantidad

    if len(mejores) < 2:
        return None, None, 0.0

    ordenadas = sorted(mejores.items(), key=lambda elemento: elemento[1])
    mejor_vocal, mejor_distancia = ordenadas[0]
    segunda_distancia = ordenadas[1][1]
    margen = (segunda_distancia - mejor_distancia) / max(segunda_distancia, 1e-9)

    # Umbrales mas estrictos: una pose dudosa no produce ninguna vocal.
    if mejor_distancia > 0.22 or margen < 0.15:
        return None, mejor_distancia, margen
    return mejor_vocal, mejor_distancia, margen


# ------------------------------------------------------------
# CALIBRACION Y COORDENADAS 3D
# ------------------------------------------------------------

def medir_referencia_px(puntos, ancho, alto):
    """Distancia en pixeles entre muñeca (0) y nudillo medio (9)."""
    x0, y0 = puntos[0][0] * ancho, puntos[0][1] * alto
    x9, y9 = puntos[9][0] * ancho, puntos[9][1] * alto
    return math.hypot(x9 - x0, y9 - y0)


def calcular_distancia_cm(puntos, ancho, alto):
    if ancho_referencia_px is None or ancho_referencia_px <= 0:
        return None

    ancho_actual = medir_referencia_px(puntos, ancho, alto)
    if ancho_actual <= 0:
        return None

    # Modelo de camara estenopeica: el tamaño aparente disminuye
    # aproximadamente en proporcion inversa a la distancia.
    return (ancho_referencia_px * distancia_referencia_cm) / ancho_actual


def calcular_posicion_3d(puntos, distancia_cm, ancho, alto):
    """
    Posicion aproximada respecto al centro de la camara.
    X: derecha, Y: arriba, Z: profundidad; unidades en centimetros.
    Se usa el centro de la palma (landmarks 0, 5, 9, 13 y 17).
    La focal se aproxima suponiendo un campo visual horizontal de 60 grados.
    """
    ids = (0, 5, 9, 13, 17)
    u = sum(puntos[i][0] * ancho for i in ids) / len(ids)
    v = sum(puntos[i][1] * alto for i in ids) / len(ids)

    campo_visual_x = math.radians(60.0)
    fx = ancho / (2.0 * math.tan(campo_visual_x / 2.0))
    campo_visual_y = 2.0 * math.atan(math.tan(campo_visual_x / 2.0) * alto / ancho)
    fy = alto / (2.0 * math.tan(campo_visual_y / 2.0))

    x = ((u - ancho / 2.0) * distancia_cm) / fx
    y = ((alto / 2.0 - v) * distancia_cm) / fy
    z = distancia_cm
    return [x, y, z]


def restar_vectores(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def multiplicar_vector(vector, factor):
    return [componente * factor for componente in vector]


def magnitud(vector):
    return math.sqrt(sum(componente ** 2 for componente in vector))


def suavizar(anterior, actual, factor=0.35):
    if anterior is None:
        return actual[:]
    return [
        anterior[i] * (1.0 - factor) + actual[i] * factor
        for i in range(3)
    ]


def suavizar_escalar(anterior, actual, factor=0.12):
    if anterior is None:
        return actual
    return anterior * (1.0 - factor) + actual * factor


def estabilizar_posicion(anterior, actual):
    """Suavizado ligero para quitar vibracion sin retrasar el movimiento."""
    filtrada = suavizar(anterior, actual, 0.68)
    if anterior is not None:
        for i in range(3):
            if abs(filtrada[i] - anterior[i]) < 0.004:
                filtrada[i] = anterior[i]
    return filtrada


def calcular_posicion_punta_3d(punto, distancia_cm, ancho, alto):
    """Proyecta la punta de un dedo a coordenadas de camara aproximadas (cm)."""
    campo_visual_x = math.radians(60.0)
    fx = ancho / (2.0 * math.tan(campo_visual_x / 2.0))
    campo_visual_y = 2.0 * math.atan(
        math.tan(campo_visual_x / 2.0) * alto / ancho
    )
    fy = alto / (2.0 * math.tan(campo_visual_y / 2.0))
    z = distancia_cm + float(punto[2]) * ancho * distancia_cm / max(fx, 1.0)
    x = ((float(punto[0]) * ancho - ancho / 2.0) * z) / fx
    y = ((alto / 2.0 - float(punto[1]) * alto) * z) / fy
    return [x, y, z]


def interpretar_direccion(vector, tolerancia=0.05):
    """Traduce los signos de XYZ a una direccion comprensible."""
    x, y, z = vector
    partes = []
    if x > tolerancia:
        partes.append("der")
    elif x < -tolerancia:
        partes.append("izq")
    if y > tolerancia:
        partes.append("arr")
    elif y < -tolerancia:
        partes.append("abajo")
    if z > tolerancia:
        partes.append("aleja")
    elif z < -tolerancia:
        partes.append("acerca")
    return "/".join(partes) if partes else "reposo"


def dibujar_tablas_vectores_dedos(frame, datos_dedos):
    """Tres tablas P/V/A, cada una con los cinco dedos y su direccion."""
    alto, ancho = frame.shape[:2]
    margen = 14
    y0 = alto - 292
    alto_panel = 278
    ancho_panel = ancho - margen * 2
    if y0 < 0 or ancho_panel < 900:
        return

    fondo = frame.copy()
    cv2.rectangle(fondo, (margen, y0), (ancho - margen, y0 + alto_panel),
                  (18, 25, 38), -1)
    cv2.addWeighted(fondo, 0.94, frame, 0.06, 0, frame)

    tarjetas = [
        ("P  POSICION", "r_f(t) = (x_f(t), y_f(t), z_f(t))", "P", (235, 150, 75), "cm"),
        ("V  VELOCIDAD", "v_f(t) ~= [r_f(t)-r_f(t-dt)] / dt", "V", (40, 175, 245), "cm/s"),
        ("A  ACELERACION", "a_f(t) ~= [v_f(t)-v_f(t-dt)] / dt", "A", (205, 105, 220), "cm/s2"),
    ]
    separacion = 9
    tarjeta_w = (ancho_panel - separacion * 2) // 3
    colores = {
        "Pulgar": (0, 180, 255), "Indice": (0, 220, 0),
        "Medio": (255, 180, 0), "Anular": (255, 0, 180),
        "Menique": (180, 80, 255),
    }

    for n, (titulo, ecuacion, clave, color, unidad) in enumerate(tarjetas):
        x = margen + n * (tarjeta_w + separacion)
        cv2.rectangle(frame, (x, y0), (x + tarjeta_w, y0 + alto_panel),
                      (48, 59, 76), 1, cv2.LINE_AA)
        cv2.putText(frame, titulo, (x + 12, y0 + 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        cv2.putText(frame, ecuacion, (x + 12, y0 + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.31, (220, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(frame, "DEDO", (x + 10, y0 + 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.27, (165, 180, 200), 1)
        columnas = [("X", 88), ("Y", 133), ("Z", 178), ("MAG", 226), ("DIR", 286)]
        for etiqueta, dx in columnas:
            cv2.putText(frame, etiqueta, (x + dx, y0 + 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.26, (165, 180, 200), 1)
        cv2.line(frame, (x + 8, y0 + 78), (x + tarjeta_w - 8, y0 + 78),
                 (85, 99, 120), 1)

        for fila, (nombre, _) in enumerate(PUNTAS_DEDOS):
            y = y0 + 101 + fila * 27
            registro = datos_dedos.get(nombre)
            vector = registro.get(clave) if registro else None
            if vector is None:
                vector = [0.0, 0.0, 0.0]
                direccion = "--"
                magnitud_valor = 0.0
                color_texto = (115, 125, 140)
            else:
                direccion = interpretar_direccion(vector)
                magnitud_valor = magnitud(vector)
                color_texto = (235, 239, 245)
            cv2.circle(frame, (x + 14, y - 4), 4, colores[nombre], -1, cv2.LINE_AA)
            cv2.putText(frame, nombre, (x + 23, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.29, (235, 239, 245), 1, cv2.LINE_AA)
            valores = [vector[0], vector[1], vector[2], magnitud_valor]
            for valor, (_, dx) in zip(valores, columnas[:4]):
                cv2.putText(frame, "{:+.1f}".format(valor), (x + dx, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.27, color_texto, 1, cv2.LINE_AA)
            cv2.putText(frame, direccion[:13], (x + 286, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.25, color, 1, cv2.LINE_AA)

        cv2.putText(frame, "Unidad: " + unidad, (x + 12, y0 + 246),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.27, (170, 185, 205), 1)

    nota = "+X derecha | +Y arriba | +Z se aleja de la camara. Los signos negativos indican el sentido opuesto."
    cv2.putText(frame, nota, (margen + 8, y0 + alto_panel - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.29, (210, 220, 232), 1, cv2.LINE_AA)


def dibujar_grafica_3d(frame, posicion, velocidad, aceleracion, trayectoria=None):
    """Representa P, V y A como vectores 3D en proyeccion isometrica."""
    alto_frame, ancho_frame = frame.shape[:2]
    w, h = 570, 286
    x0, y0 = ancho_frame - w - 16, 105
    if x0 < 0 or y0 + h > alto_frame:
        return

    panel = frame[y0:y0 + h, x0:x0 + w]
    panel[:] = (247, 248, 250)
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (145, 155, 170), 1)
    cv2.putText(panel, "VECTORES 3D - DEDO INDICE", (12, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 30, 40), 1, cv2.LINE_AA)
    cv2.putText(panel, "P, V y A del extremo del dedo indice", (12, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (80, 85, 95), 1, cv2.LINE_AA)

    paneles = [
        ("P(t) POSICION", posicion, (35, 55, 220), 18.0, "cm", "r"),
        ("V(t) VELOCIDAD", velocidad, (0, 135, 225), 35.0, "cm/s", "v"),
        ("A(t) ACELERACION", aceleracion, (175, 45, 175), 80.0, "cm/s2", "a"),
    ]
    ancho_panel = 184
    for n, (titulo, vector, color, referencia, unidad, simbolo) in enumerate(paneles):
        izquierda = 5 + n * 188
        derecha = izquierda + ancho_panel
        cv2.rectangle(panel, (izquierda, 47), (derecha, 259), (225, 229, 235), 1)
        cv2.putText(panel, titulo, (izquierda + 7, 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)
        cx, cy = izquierda + 91, 151

        # Ejes 3D isometricos: X derecha-abajo, Y vertical, Z izquierda-abajo.
        eje = 43
        ejes = {
            "X": (cx + eje, cy + int(eje * 0.50)),
            "Y": (cx, cy - eje),
            "Z": (cx - eje, cy + int(eje * 0.50)),
        }
        cv2.line(panel, (cx, cy), ejes["X"], (145, 150, 160), 1, cv2.LINE_AA)
        cv2.line(panel, (cx, cy), ejes["Y"], (145, 150, 160), 1, cv2.LINE_AA)
        cv2.line(panel, (cx, cy), ejes["Z"], (145, 150, 160), 1, cv2.LINE_AA)
        for letra, punto in ejes.items():
            cv2.putText(panel, letra, (punto[0] + 3, punto[1] - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (75, 80, 90), 1, cv2.LINE_AA)
        cv2.circle(panel, (cx, cy), 3, (50, 50, 50), -1)

        if vector is None:
            cv2.putText(panel, "Esperando datos", (izquierda + 36, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (110, 110, 110), 1)
            continue

        vx, vy, vz = vector
        magnitud_total = magnitud(vector)
        # Proyeccion isometrica de las tres componentes XYZ.
        escala = 58.0 / max(magnitud_total, referencia * 0.18, 1e-6)
        dx = (vx - vz) * 0.707 * escala
        dy = (-vy + (vx + vz) * 0.354) * escala
        longitud = math.hypot(dx, dy)
        if longitud > 1.0:
            factor = min(1.0, 66.0 / longitud)
            fin = (int(cx + dx * factor), int(cy + dy * factor))
            cv2.arrowedLine(panel, (cx, cy), fin, color, 3,
                            cv2.LINE_AA, tipLength=0.22)
        else:
            cv2.circle(panel, (cx, cy), 5, color, 2)

        cv2.putText(panel, "{} = ({:+.1f}, {:+.1f}, {:+.1f})".format(
            simbolo, vx, vy, vz), (izquierda + 7, 207),
            cv2.FONT_HERSHEY_SIMPLEX, 0.34, (45, 50, 60), 1, cv2.LINE_AA)
        cv2.putText(panel, "||{}|| = {:.2f} {}".format(
            simbolo, magnitud_total, unidad), (izquierda + 7, 226),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
        cv2.putText(panel, "Escala visual independiente", (izquierda + 7, 246),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (95, 100, 110), 1, cv2.LINE_AA)

    cv2.putText(panel, "v(t) = dr/dt", (18, 276), cv2.FONT_HERSHEY_SIMPLEX,
                0.34, (0, 115, 205), 1, cv2.LINE_AA)
    cv2.putText(panel, "a(t) = dv/dt = d2r/dt2", (205, 276),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (150, 35, 150), 1, cv2.LINE_AA)

def dibujar_regla_distancia(frame, distancia_cm, referencia_cm=70.0,
                            x0=None, y0=None, ancho=340, alto=88):
    """Escala de distancia compacta, integrada con el panel azul noche/cian."""
    alto_frame, ancho_frame = frame.shape[:2]
    w, h = ancho, alto
    if x0 is None:
        x0 = ancho_frame - w - 18
    if y0 is None:
        y0 = 16
    x1, y1 = min(ancho_frame - 1, x0 + w), min(alto_frame - 1, y0 + h)
    w, h = x1 - x0, y1 - y0
    if w < 100 or h < 55:
        return

    fondo = frame.copy()
    cv2.rectangle(fondo, (x0, y0), (x1, y1), (48, 35, 27), -1)
    cv2.addWeighted(fondo, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (82, 105, 130), 1, cv2.LINE_AA)

    cv2.putText(frame, "DISTANCIA", (x0 + 12, y0 + 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 205, 225), 1, cv2.LINE_AA)
    lectura = "-- cm" if distancia_cm is None else f"{distancia_cm:.1f} cm"
    cv2.putText(frame, lectura, (x1 - 92, y0 + 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.39, (90, 220, 225), 1, cv2.LINE_AA)

    minimo, maximo = 20.0, 100.0
    xa, xb = x0 + 14, x1 - 14
    y = y0 + int(h * 0.62)
    cv2.line(frame, (xa, y), (xb, y), (105, 145, 175), 2, cv2.LINE_AA)

    def x_de_valor(valor):
        valor = max(minimo, min(maximo, valor))
        return int(xa + (valor - minimo) / (maximo - minimo) * (xb - xa))

    for valor in range(20, 101, 5):
        x = x_de_valor(float(valor))
        principal = valor % 20 == 0
        largo = 10 if principal else 5
        color = (90, 220, 225) if principal else (105, 145, 175)
        cv2.line(frame, (x, y - largo), (x, y + 3), color,
                 2 if principal else 1, cv2.LINE_AA)
        if principal:
            cv2.putText(frame, str(valor), (x - 8, y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.23, (190, 205, 220), 1, cv2.LINE_AA)

    x_ref = x_de_valor(referencia_cm)
    cv2.line(frame, (x_ref, y - 13), (x_ref, y + 5), (100, 220, 160), 2, cv2.LINE_AA)
    cv2.putText(frame, "REFERENCIA 70 cm", (x0 + 12, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.22, (115, 205, 165), 1, cv2.LINE_AA)

    if distancia_cm is not None and math.isfinite(distancia_cm):
        x_actual = x_de_valor(distancia_cm)
        cv2.circle(frame, (x_actual, y), 5, (90, 220, 225), -1, cv2.LINE_AA)
        cv2.circle(frame, (x_actual, y), 8, (225, 245, 245), 1, cv2.LINE_AA)


# ------------------------------------------------------------
# INTERFAZ INTEGRADA: CAMARA + VOCAL + MOVIMIENTO + CALCULO VECTORIAL
# ------------------------------------------------------------

def texto_panel(img, texto, xy, escala=0.48, color=(230, 235, 242), grosor=1):
    cv2.putText(img, str(texto), xy, cv2.FONT_HERSHEY_SIMPLEX,
                escala, color, grosor, cv2.LINE_AA)


def proyectar_vector_3d(vector, centro, escala):
    """Proyeccion isometrica sencilla: X derecha, Y arriba, Z profundidad."""
    vx, vy, vz = vector
    cx, cy = centro
    px = (vx - vz) * 0.707 * escala
    py = (-vy + (vx + vz) * 0.354) * escala
    return (int(cx + px), int(cy + py))


def dibujar_graficas_vectores(lienzo, x0, y0, x1, y1, registro):
    """Dibuja P, V y A como vectores XYZ reales en perspectiva isometrica."""
    fondo = (32, 22, 17)
    tarjeta = (48, 35, 27)
    borde = (78, 98, 120)
    colores = {
        "P": (235, 178, 91),
        "V": (95, 190, 245),
        "A": (205, 135, 225),
    }
    paneles = [
        ("POSICION", "P", "cm", "Ubicacion del dedo"),
        ("VELOCIDAD", "V", "cm/s", "Direccion y rapidez"),
        ("ACELERACION", "A", "cm/s²", "Cambio de velocidad"),
    ]
    cv2.rectangle(lienzo, (x0, y0), (x1, y1), fondo, -1)
    cv2.rectangle(lienzo, (x0, y0), (x1, y1), borde, 1, cv2.LINE_AA)
    texto_panel(lienzo, "VECTORES EN EL ESPACIO 3D  |  PROYECCION ISOMETRICA",
                (x0 + 13, y0 + 22), 0.34, (220, 231, 244), 1)

    ancho_total = x1 - x0
    separacion = 9
    ancho_card = (ancho_total - 28 - 2 * separacion) // 3
    for i, (titulo, clave, unidad, descripcion) in enumerate(paneles):
        px = x0 + 10 + i * (ancho_card + separacion)
        py = y0 + 32
        pw, ph = ancho_card, y1 - y0 - 42
        color = colores[clave]
        cv2.rectangle(lienzo, (px, py), (px + pw, py + ph), tarjeta, -1)
        cv2.rectangle(lienzo, (px, py), (px + pw, py + ph), (91, 111, 133), 1, cv2.LINE_AA)
        texto_panel(lienzo, titulo, (px + 10, py + 20), 0.35, color, 1)
        texto_panel(lienzo, descripcion, (px + 10, py + 37), 0.26, (180, 198, 218), 1)

        gx0, gx1 = px + 17, px + pw - 17
        gy0, gy1 = py + 43, py + 157
        centro = ((gx0 + gx1) // 2 - 2, (gy0 + gy1) // 2 + 1)
        radio = 42
        # Ejes con flechas y etiquetas, dibujados desde el origen.
        finales = {
            "X": (centro[0] + radio, centro[1] + int(radio * 0.50)),
            "Y": (centro[0], centro[1] - radio),
            "Z": (centro[0] - int(radio * 0.82), centro[1] + int(radio * 0.50)),
        }
        for eje, fin in finales.items():
            cv2.arrowedLine(lienzo, centro, fin, (135, 153, 174), 1,
                            cv2.LINE_AA, tipLength=0.16)
            desplazamiento = (5, 4) if eje != "Y" else (-4, -5)
            texto_panel(lienzo, eje, (fin[0] + desplazamiento[0], fin[1] + desplazamiento[1]),
                        0.30, (220, 230, 242), 1)
        cv2.circle(lienzo, centro, 3, (230, 236, 244), -1, cv2.LINE_AA)
        vector = registro.get(clave) if registro else None
        if vector is None:
            texto_panel(lienzo, "Esperando mediciones...", (px + 20, py + 108),
                        0.25, (170, 187, 207), 1)
            continue

        vector = tuple(float(v) for v in vector)
        norma = magnitud(vector)
        # La escala se adapta a cada magnitud; el valor real se conserva en la lectura.
        escala = 48.0 / max(max(abs(v) for v in vector), 1e-6)
        extremo = proyectar_vector_3d(vector, centro, escala)
        # Se muestra únicamente el vector resultante sobre los tres ejes XYZ.
        # No se dibujan proyecciones, cuadrículas ni líneas auxiliares.
        cv2.arrowedLine(lienzo, centro, extremo, color, 3, cv2.LINE_AA, tipLength=0.18)
        cv2.circle(lienzo, extremo, 4, color, -1, cv2.LINE_AA)
        # Componentes en etiquetas separadas: mayor contraste y espacio entre cifras.
        # Cada eje tiene su propio color y fondo para evitar que los valores se junten.
        colores_ejes = {"X": (90, 190, 250), "Y": (105, 220, 165), "Z": (225, 170, 105)}
        ancho_chip = (pw - 24) // 3
        for j, (eje, valor) in enumerate(zip(("X", "Y", "Z"), vector)):
            cx = px + 8 + j * (ancho_chip + 4)
            cy = py + 163
            cv2.rectangle(lienzo, (cx, cy), (cx + ancho_chip, cy + 48),
                          (29, 38, 49), -1, cv2.LINE_AA)
            cv2.rectangle(lienzo, (cx, cy), (cx + ancho_chip, cy + 48),
                          colores_ejes[eje], 2, cv2.LINE_AA)
            (ew, _), _ = cv2.getTextSize(eje, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 2)
            texto_panel(lienzo, eje, (cx + (ancho_chip - ew) // 2, cy + 16),
                        0.38, colores_ejes[eje], 2)
            valor_txt = "{:+.1f}".format(valor)
            (tw, _), _ = cv2.getTextSize(valor_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.47, 2)
            texto_panel(lienzo, valor_txt, (cx + (ancho_chip - tw) // 2, cy + 42),
                        0.47, (250, 252, 255), 2)
        texto_panel(lienzo, "|{}| = {:.2f} {}".format(clave.lower(), norma, unidad),
                    (px + 9, py + 229), 0.41, color, 2)



def dibujar_dashboard(frame_camara, vocal, estado_seleccion, estado_movimiento,
                      distancia_cm, rapidez, dedo_activo, modo_analisis,
                      datos_vectores, direccion_movimiento, trayectoria_indice=None):
    """Panel integrado con grafica espacial, datos vectoriales y ecuaciones."""
    W, H = 1600, 900
    cabecera = 68
    izquierda = 1000
    lienzo = np.zeros((H, W, 3), dtype=np.uint8)
    lienzo[:] = (32, 22, 17)

    cv2.rectangle(lienzo, (0, 0), (W, cabecera), (49, 35, 27), -1)
    texto_panel(lienzo, "MONOVOCALES", (26, 31), 0.82, (245, 248, 252), 2)
    texto_panel(lienzo, "RECONOCIMIENTO LSM  |  ANALISIS DE CALCULO VECTORIAL", (28, 54),
                0.38, (165, 185, 205), 1)
    texto_panel(lienzo, "R  CAMBIAR MANO     1  INDICE     5  TODOS LOS DEDOS     ESPACIO  SALIR",
                (840, 40), 0.39, (215, 225, 238), 1)

    # Camara y estado del seguimiento
    cv2.rectangle(lienzo, (16, 84), (izquierda - 16, 744), (70, 54, 43), -1)
    texto_panel(lienzo, "CAMARA Y SEGUIMIENTO", (30, 111), 0.43, (190, 210, 230), 1)
    vista = cv2.resize(frame_camara, (960, 540), interpolation=cv2.INTER_AREA)
    lienzo[132:672, 36:996] = vista
    cv2.rectangle(lienzo, (16, 758), (izquierda - 16, 884), (49, 35, 27), -1)
    texto_panel(lienzo, "SEGUIMIENTO", (32, 786), 0.38, (145, 175, 205), 1)
    texto_panel(lienzo, estado_seleccion, (32, 815), 0.46,
                (80, 220, 160) if "BLOQUEADA" in estado_seleccion else (0, 190, 245), 1)
    texto_panel(lienzo, "DISTANCIA ESTIMADA: " + ("--" if distancia_cm is None else f"{distancia_cm:.1f} cm"),
                (32, 852), 0.40, (210, 220, 232), 1)
    dibujar_regla_distancia(lienzo, distancia_cm, 70.0,
                            x0=620, y0=775, ancho=345, alto=96)

    x0, x1 = 1016, 1584
    cv2.rectangle(lienzo, (x0, 84), (x1, 218), (58, 42, 31), -1)
    texto_panel(lienzo, "VOCAL RECONOCIDA", (x0 + 18, 112), 0.42, (160, 185, 210), 1)
    texto_panel(lienzo, vocal if vocal else "—", (x0 + 22, 194), 2.25,
                (60, 230, 220) if vocal else (105, 120, 140), 3)
    texto_panel(lienzo, "Detectando senal" if vocal else "Esperando una pose reconocible",
                (x0 + 145, 170), 0.48, (225, 232, 240), 1)

    cv2.rectangle(lienzo, (x0, 230), (x1, 345), (58, 42, 31), -1)
    texto_panel(lienzo, "MOVIMIENTO DE LA MANO", (x0 + 18, 258), 0.40, (160, 185, 210), 1)
    texto_panel(lienzo, estado_movimiento.upper(), (x0 + 18, 296), 0.58,
                (80, 220, 160) if estado_movimiento == "En reposo" else (0, 195, 245), 1)
    texto_panel(lienzo, f"Rapidez: {rapidez:.2f} cm/s", (x0 + 250, 296), 0.43, (230, 235, 242), 1)
    texto_panel(lienzo, "Direccion: " + direccion_movimiento + " | Dedo: " + dedo_activo,
                (x0 + 18, 326), 0.31, (205, 215, 228), 1)

    cv2.rectangle(lienzo, (x0, 357), (x1, 408), (39, 51, 68), -1)
    texto_panel(lienzo, "ANALISIS:", (x0 + 16, 389), 0.40, (180, 195, 215), 1)
    modo_txt = "SOLO DEDO INDICE" if modo_analisis == "indice" else "TODOS LOS DEDOS"
    texto_panel(lienzo, modo_txt, (x0 + 150, 389), 0.48, (90, 220, 190), 1)
    texto_panel(lienzo, "Teclas: 1 / 5", (x1 - 125, 389), 0.34, (170, 185, 205), 1)

    if modo_analisis == "indice":
        registro = datos_vectores.get("Indice", {})
        dibujar_graficas_vectores(lienzo, x0, 420, x1, 700, datos_vectores.get("Indice", {}))
        cv2.rectangle(lienzo, (x0, 712), (x1, 884), (58, 42, 31), -1)
        texto_panel(lienzo, "ECUACIONES DEL MOVIMIENTO DEL EXTREMO DEL INDICE", (x0 + 16, 740),
                    0.39, (220, 230, 242), 1)
        texto_panel(lienzo, "POSICION:    r(t) = (x(t), y(t), z(t))", (x0 + 18, 773),
                    0.44, (235, 165, 90), 1)
        texto_panel(lienzo, "VELOCIDAD:   v(t) = dr/dt", (x0 + 18, 806),
                    0.44, (80, 185, 245), 1)
        texto_panel(lienzo, "ACELERACION: a(t) = dv/dt = d2r/dt2", (x0 + 18, 839),
                    0.44, (205, 125, 225), 1)
        texto_panel(lienzo, "La flecha representa el vector resultante y los ejes X, Y y Z muestran sus componentes.",
                    (x0 + 18, 872), 0.28, (180, 200, 220), 1)
    else:
        cv2.rectangle(lienzo, (x0, 420), (x1, 700), (47, 34, 25), -1)
        texto_panel(lienzo, "DATOS VECTORIALES POR PUNTA DE DEDO", (x0 + 16, 449),
                    0.44, (220, 230, 242), 1)
        texto_panel(lienzo, "DEDO", (x0 + 16, 480), 0.31, (145, 170, 195), 1)
        texto_panel(lienzo, "P  POSICION  X / Y / Z", (x0 + 112, 480), 0.30, (235, 165, 90), 2)
        texto_panel(lienzo, "V  VELOCIDAD  X / Y / Z", (x0 + 264, 480), 0.29, (80, 185, 245), 2)
        texto_panel(lienzo, "A  ACELERACION  X / Y / Z", (x0 + 416, 480), 0.27, (205, 125, 225), 2)
        cv2.line(lienzo, (x0 + 12, 490), (x1 - 12, 490), (75, 91, 112), 1)
        color_dedos = {"Pulgar": (0, 180, 255), "Indice": (0, 220, 0),
                       "Medio": (255, 180, 0), "Anular": (255, 0, 180),
                       "Menique": (180, 80, 255)}
        for i, (nombre, _) in enumerate(PUNTAS_DEDOS):
            y = 523 + i * 36
            registro = datos_vectores.get(nombre)
            cv2.circle(lienzo, (x0 + 22, y - 5), 5, color_dedos[nombre], -1, cv2.LINE_AA)
            texto_panel(lienzo, nombre, (x0 + 34, y), 0.40, (230, 235, 242), 1)
            for clave, x in (("P", x0 + 112), ("V", x0 + 264), ("A", x0 + 416)):
                vec = registro.get(clave) if registro else None
                cadena = "Esperando datos" if vec is None else "{:+.1f} / {:+.1f} / {:+.1f}".format(*vec)
                texto_panel(lienzo, cadena, (x, y), 0.40, (250, 252, 255), 2)
                if vec is not None:
                    texto_panel(lienzo, "|{}|: {:.1f}".format(clave.lower(), magnitud(vec)),
                                (x, y + 18), 0.32, (190, 208, 228), 1)
        cv2.rectangle(lienzo, (x0, 712), (x1, 884), (58, 42, 31), -1)
        texto_panel(lienzo, "ECUACIONES Y SENTIDO DE LOS VECTORES", (x0 + 16, 740),
                    0.39, (220, 230, 242), 1)
        texto_panel(lienzo, "r(t) = (x(t), y(t), z(t))", (x0 + 18, 773),
                    0.44, (235, 165, 90), 1)
        texto_panel(lienzo, "v(t) = [r(t) - r(t-dt)] / dt", (x0 + 18, 806),
                    0.44, (80, 185, 245), 1)
        texto_panel(lienzo, "a(t) = [v(t) - v(t-dt)] / dt", (x0 + 18, 839),
                    0.44, (205, 125, 225), 1)
        texto_panel(lienzo, "+X derecha / -X izquierda | +Y arriba / -Y abajo | +Z se aleja / -Z se acerca",
                    (x0 + 18, 872), 0.28, (180, 200, 220), 1)
    return lienzo


# ------------------------------------------------------------
# CONFIGURACION DEL SELECTOR Y DETECTOR
# ------------------------------------------------------------

with open("datos_mano.json", "r", encoding="utf-8") as archivo:
    config_mano = json.load(archivo)

selector = SelectorMano(
    detecciones_necesarias=int(config_mano.get("detecciones_necesarias", 5)),
    max_desplazamiento=float(config_mano.get("max_desplazamiento", 0.12)),
    tiempo_recuperacion=60.0
)

opciones = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_hands=int(config_mano.get("numero_maximo_manos", 2)),
    # Umbrales recuperados del codigo anterior: detecta mejor cuando la mano
    # gira, cambia de pose o se mueve con rapidez.
    min_hand_detection_confidence=0.28,
    min_hand_presence_confidence=0.28,
    min_tracking_confidence=0.28
)

detector = HandLandmarker.create_from_options(opciones)

camara = cv2.VideoCapture(0)
camara.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
camara.set(cv2.CAP_PROP_FPS, 30)
camara.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Ventana de pantalla completa y resolución disponible del monitor.
try:
    import ctypes
    pantalla_ancho = ctypes.windll.user32.GetSystemMetrics(0)
    pantalla_alto = ctypes.windll.user32.GetSystemMetrics(1)
except Exception:
    pantalla_ancho, pantalla_alto = 1920, 1080

cv2.namedWindow("MONOVOCALES", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("MONOVOCALES", cv2.WND_PROP_FULLSCREEN,
                      cv2.WINDOW_FULLSCREEN)

vocal_actual = ""
vocal_confirmada = ""
contador_vocal = 0

estado_dedos = {
    nombre: {
        "posicion_anterior": None,
        "velocidad_anterior": [0.0, 0.0, 0.0],
        "velocidad_suavizada": [0.0, 0.0, 0.0],
        "aceleracion_suavizada": [0.0, 0.0, 0.0],
    }
    for nombre, _ in PUNTAS_DEDOS
}
tiempo_dedos_anterior = None
distancias_recientes = deque(maxlen=5)
distancia_suavizada = None
trayectoria_indice = deque(maxlen=90)
historial_vectores = deque(maxlen=75)
modo_analisis = "indice"


try:
    while True:
        correcto, frame = camara.read()
        if not correcto:
            print("No se pudo leer la camara.")
            break

        frame = cv2.flip(frame, 1)
        alto, ancho = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Inferencia a 960x540 para reducir carga sin cambiar coordenadas normalizadas.
        rgb_detector = cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA)
        imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_detector)

        tiempo_video = int(time.monotonic() * 1000)
        resultado = detector.detect_for_video(imagen, tiempo_video)

        indice_mano = selector.actualizar(resultado)
        if selector.identidad_cambiada:
            for estado in estado_dedos.values():
                estado["posicion_anterior"] = None
                estado["velocidad_anterior"] = [0.0, 0.0, 0.0]
                estado["velocidad_suavizada"] = [0.0, 0.0, 0.0]
                estado["aceleracion_suavizada"] = [0.0, 0.0, 0.0]
            tiempo_dedos_anterior = None
            trayectoria_indice.clear()
            historial_vectores.clear()
            selector.identidad_cambiada = False
        distancia_cm = None
        posicion = None
        velocidad = [0.0, 0.0, 0.0]
        aceleracion = [0.0, 0.0, 0.0]
        estado_movimiento = "Sin medicion"
        mano_valida = False
        datos_vectores_dedos = {}
        dedo_activo = "Indice"
        direccion_movimiento = "--"
        rapidez = 0.0

        if indice_mano is not None:
            mano = resultado.hand_landmarks[indice_mano]
            puntos = [[p.x, p.y, p.z] for p in mano]

            distancia_medida = calcular_distancia_cm(puntos, ancho, alto)
            if distancia_medida is not None:
                # Mediana corta para quitar saltos aislados y filtro gradual para estabilizar Z.
                distancias_recientes.append(distancia_medida)
                valores_ordenados = sorted(distancias_recientes)
                distancia_mediana = valores_ordenados[len(valores_ordenados) // 2]
                distancia_suavizada = suavizar_escalar(
                    distancia_suavizada, distancia_mediana, 0.35
                )
                distancia_cm = distancia_suavizada
            else:
                distancia_cm = None

            mano_valida = (
                distancia_cm is not None and distancia_cm <= distancia_maxima_cm
            )

            # La visualizacion no depende del limite de distancia:
            # si MediaPipe detecta la mano, siempre mostramos su esqueleto.
            if selector.geometria_valida(mano):
                dibujar_esqueleto_mano(frame, mano)

            if mano_valida:
                if esqueleto_valido(puntos):
                    puntos_normalizados = normalizar_puntos(puntos)
                    vocal, distancia_clasificacion, margen = reconocer_vocal(puntos_normalizados)
                else:
                    vocal = None

                if vocal is None:
                    vocal_actual = ""
                    vocal_confirmada = ""
                    contador_vocal = 0
                else:
                    if vocal == vocal_actual:
                        contador_vocal += 1
                    else:
                        vocal_actual = vocal
                        contador_vocal = 1
                    if contador_vocal >= 3:
                        vocal_confirmada = vocal

                # Analisis independiente de las cinco puntas de los dedos.
                ahora = time.perf_counter()
                dt = (ahora - tiempo_dedos_anterior
                      if tiempo_dedos_anterior is not None else None)
                datos_vectores_dedos = {}
                dedos_a_calcular = (PUNTAS_DEDOS if modo_analisis == "todos"
                                    else (("Indice", 8),))
                for nombre, indice_punta in dedos_a_calcular:
                    estado = estado_dedos[nombre]
                    posicion_punta = calcular_posicion_punta_3d(
                        puntos[indice_punta], distancia_cm, ancho, alto
                    )
                    # Vector de posicion: desde el origen de la camara hasta
                    # la punta de cada dedo, en centimetros aproximados.
                    posicion_relativa = posicion_punta[:]

                    velocidad = [0.0, 0.0, 0.0]
                    aceleracion = [0.0, 0.0, 0.0]
                    if (estado["posicion_anterior"] is not None and
                            dt is not None and 0.004 < dt < 0.30):
                        velocidad_medida = multiplicar_vector(
                            restar_vectores(posicion_relativa,
                                            estado["posicion_anterior"]),
                            1.0 / dt
                        )
                        velocidad = suavizar(
                            estado["velocidad_suavizada"], velocidad_medida, 0.58
                        )
                        aceleracion_medida = multiplicar_vector(
                            restar_vectores(velocidad,
                                            estado["velocidad_anterior"]),
                            1.0 / dt
                        )
                        aceleracion = suavizar(
                            estado["aceleracion_suavizada"], aceleracion_medida, 0.42
                        )

                    estado["posicion_anterior"] = posicion_relativa[:]
                    estado["velocidad_anterior"] = velocidad[:]
                    estado["velocidad_suavizada"] = velocidad[:]
                    estado["aceleracion_suavizada"] = aceleracion[:]
                    datos_vectores_dedos[nombre] = {
                        "P": posicion_relativa[:],
                        "V": velocidad[:],
                        "A": aceleracion[:],
                    }
                    if nombre == "Indice" and modo_analisis == "indice":
                        trayectoria_indice.append(tuple(posicion_relativa))

                tiempo_dedos_anterior = ahora
                # El estado global de movimiento usa el indice en modo individual;
                # en modo completo identifica el dedo con mayor rapidez.
                dedo_activo = "Indice"
                if modo_analisis == "todos" and datos_vectores_dedos:
                    dedo_activo = max(datos_vectores_dedos,
                                      key=lambda n: magnitud(datos_vectores_dedos[n]["V"]))
                indice_datos = datos_vectores_dedos.get(dedo_activo)
                if indice_datos:
                    posicion = indice_datos["P"]
                    velocidad = indice_datos["V"]
                    aceleracion = indice_datos["A"]
                rapidez = magnitud(velocidad)
                estado_movimiento = "En reposo" if rapidez < 1.5 else "En movimiento"
                direccion_movimiento = interpretar_direccion(velocidad)
                if modo_analisis == "indice" and indice_datos:
                    historial_vectores.append({
                        "P": indice_datos["P"][:],
                        "V": indice_datos["V"][:],
                        "A": indice_datos["A"][:],
                    })
            else:
                vocal_actual = ""
                vocal_confirmada = ""
                contador_vocal = 0
                tiempo_dedos_anterior = None
                trayectoria_indice.clear()
                historial_vectores.clear()
                for estado in estado_dedos.values():
                    estado["posicion_anterior"] = None
                    estado["velocidad_anterior"] = [0.0, 0.0, 0.0]
                    estado["velocidad_suavizada"] = [0.0, 0.0, 0.0]
                    estado["aceleracion_suavizada"] = [0.0, 0.0, 0.0]
        else:
            vocal_actual = ""
            vocal_confirmada = ""
            contador_vocal = 0
            tiempo_dedos_anterior = None
            trayectoria_indice.clear()
            for estado in estado_dedos.values():
                estado["posicion_anterior"] = None
                estado["velocidad_anterior"] = [0.0, 0.0, 0.0]
                estado["velocidad_suavizada"] = [0.0, 0.0, 0.0]
                estado["aceleracion_suavizada"] = [0.0, 0.0, 0.0]
            # Se conserva el origen de cada dedo; no se cambia de identidad.

        if not selector.seleccionada:
            estado_seleccion = "ESPERANDO SENAL: muestra una palma abierta"
        elif selector.esperando_reaparicion or indice_mano is None:
            estado_seleccion = "MANO BLOQUEADA - perdida; R para elegir otra"
        else:
            estado_seleccion = "MANO BLOQUEADA - siguiendo la primera seleccion"

        vista = dibujar_dashboard(
            frame, vocal_confirmada, estado_seleccion, estado_movimiento,
            distancia_cm, rapidez, dedo_activo, modo_analisis,
            datos_vectores_dedos, direccion_movimiento, trayectoria_indice
        )
        cv2.imshow("MONOVOCALES", vista)
        tecla = cv2.waitKeyEx(1) & 0xFF

        if tecla == ord("1"):
            modo_analisis = "indice"
            for nombre, estado in estado_dedos.items():
                estado["posicion_anterior"] = None
                estado["velocidad_anterior"] = [0.0, 0.0, 0.0]
                estado["velocidad_suavizada"] = [0.0, 0.0, 0.0]
                estado["aceleracion_suavizada"] = [0.0, 0.0, 0.0]
            tiempo_dedos_anterior = None
            trayectoria_indice.clear()
            historial_vectores.clear()

        if tecla == ord("5"):
            modo_analisis = "todos"
            for estado in estado_dedos.values():
                estado["posicion_anterior"] = None
                estado["velocidad_anterior"] = [0.0, 0.0, 0.0]
                estado["velocidad_suavizada"] = [0.0, 0.0, 0.0]
                estado["aceleracion_suavizada"] = [0.0, 0.0, 0.0]
            tiempo_dedos_anterior = None
            historial_vectores.clear()

        if tecla in (ord("r"), ord("R")):
            selector.reiniciar()
            vocal_actual = ""
            vocal_confirmada = ""
            contador_vocal = 0
            for estado in estado_dedos.values():
                estado["posicion_anterior"] = None
                estado["velocidad_anterior"] = [0.0, 0.0, 0.0]
                estado["velocidad_suavizada"] = [0.0, 0.0, 0.0]
                estado["aceleracion_suavizada"] = [0.0, 0.0, 0.0]
            tiempo_dedos_anterior = None
            distancias_recientes.clear()
            distancia_suavizada = None
            trayectoria_indice.clear()
            historial_vectores.clear()

        if tecla == 32:
            break

finally:
    camara.release()
    cv2.destroyAllWindows()
    detector.close()
