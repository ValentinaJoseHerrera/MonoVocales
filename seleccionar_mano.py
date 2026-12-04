import math
import time


class SelectorMano:
    """Mantiene la identidad seleccionada y evita sustituirla por otra mano.

    La identidad queda bloqueada hasta que el usuario presiona R. Si la mano
    desaparece, se espera su regreso; nunca se selecciona otra automaticamente.
    """

    def __init__(self, detecciones_necesarias=8, max_desplazamiento=0.12,
                 tiempo_recuperacion=60.0):
        self.detecciones_necesarias = detecciones_necesarias
        self.max_desplazamiento = max_desplazamiento
        self.tiempo_recuperacion = tiempo_recuperacion
        self.reiniciar()

    @staticmethod
    def centro(landmarks):
        ids = (0, 5, 9, 13, 17)
        return (sum(landmarks[i].x for i in ids) / 5,
                sum(landmarks[i].y for i in ids) / 5)

    @staticmethod
    def muneca(landmarks):
        return (landmarks[0].x, landmarks[0].y)

    @staticmethod
    def escala(landmarks):
        return max(math.hypot(landmarks[0].x - landmarks[9].x,
                              landmarks[0].y - landmarks[9].y), 1e-5)

    @staticmethod
    def ancho_palma(landmarks):
        return max(math.hypot(landmarks[5].x - landmarks[17].x,
                              landmarks[5].y - landmarks[17].y), 1e-5)

    @staticmethod
    def palma_abierta(landmarks):
        """Seña de inicio: palma abierta, independiente de la orientación."""
        if len(landmarks) != 21:
            return False
        muneca = landmarks[0]
        dedos = ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17))
        extendidos = 0
        for punta, articulacion, base in dedos:
            d_punta = math.hypot(landmarks[punta].x - muneca.x,
                                 landmarks[punta].y - muneca.y)
            d_art = math.hypot(landmarks[articulacion].x - muneca.x,
                               landmarks[articulacion].y - muneca.y)
            d_base = math.hypot(landmarks[base].x - muneca.x,
                                landmarks[base].y - muneca.y)
            if d_punta > d_art * 1.08 and d_punta > d_base * 1.12:
                extendidos += 1

        # El pulgar se compara con su articulación y con la base del índice.
        d_pulgar = math.hypot(landmarks[4].x - muneca.x,
                              landmarks[4].y - muneca.y)
        d_art_pulgar = math.hypot(landmarks[2].x - muneca.x,
                                  landmarks[2].y - muneca.y)
        pulgar_extendido = d_pulgar > d_art_pulgar * 1.08
        return extendidos >= 3 and pulgar_extendido

    @staticmethod
    def geometria_valida(landmarks):
        """Filtro inicial tolerante: evita descartar manos válidas por una pose."""
        if len(landmarks) != 21:
            return False
        for p in landmarks:
            if not all(math.isfinite(v) for v in (p.x, p.y, p.z)):
                return False
            if p.x < -0.04 or p.x > 1.04 or p.y < -0.04 or p.y > 1.04:
                return False
        escala = math.hypot(landmarks[0].x - landmarks[9].x,
                            landmarks[0].y - landmarks[9].y)
        return 0.012 <= escala <= 0.65

    @staticmethod
    def obtener_lateralidad(resultado, indice):
        try:
            return resultado.handedness[indice][0].category_name
        except (AttributeError, IndexError, TypeError):
            return None

    @staticmethod
    def firma(landmarks):
        """Huella geométrica de la palma usando sus cinco puntos base.

        Se compara la forma de la palma y no la apertura de los dedos, para
        tolerar cambios de seña sin perder la referencia de la mano elegida.
        """
        ids = (0, 5, 9, 13, 17)
        puntos = [landmarks[i] for i in ids]
        escala = max(math.dist((puntos[0].x, puntos[0].y),
                               (puntos[2].x, puntos[2].y)), 1e-5)
        firma = []
        for i in range(len(puntos)):
            for j in range(i + 1, len(puntos)):
                firma.append(math.dist((puntos[i].x, puntos[i].y),
                                       (puntos[j].x, puntos[j].y)) / escala)
        return tuple(firma)

    def reiniciar(self):
        self.contador_gesto = 0
        self.seleccionada = False
        self.indice_actual = None
        self.lateralidad = None
        self.ultimo_centro = None
        self.ultima_muneca = None
        self.ultima_escala = None
        self.ultimo_ancho_palma = None
        self.firma_palma = None
        self.velocidad_centro = (0.0, 0.0)
        self.velocidad_muneca = (0.0, 0.0)
        self.ultimo_tiempo = None
        self.tiempo_perdida = None
        self.esperando_reaparicion = False
        self.ultima_mano = None
        self.candidato_inicio_centro = None
        self.candidato_inicio_lateralidad = None
        self.contador_reseleccion = 0
        self.centro_reseleccion = None
        self.lateralidad_reseleccion = None
        self.identidad_cambiada = False

    def centro_predicho(self, ahora):
        if self.ultimo_centro is None or self.ultimo_tiempo is None:
            return None
        dt = max(0.0, min(1.20, ahora - self.ultimo_tiempo))
        return (self.ultimo_centro[0] + self.velocidad_centro[0] * dt,
                self.ultimo_centro[1] + self.velocidad_centro[1] * dt)

    def puntuar_candidato(self, landmarks, lateralidad, ahora):
        centro = self.centro(landmarks)
        muneca = self.muneca(landmarks)
        dt = max(0.0, min(1.20, ahora - self.ultimo_tiempo))
        pred_centro = self.centro_predicho(ahora)
        pred_muneca = (self.ultima_muneca[0] + self.velocidad_muneca[0] * dt,
                       self.ultima_muneca[1] + self.velocidad_muneca[1] * dt)
        d_centro = math.dist(centro, pred_centro)
        d_muneca = math.dist(muneca, pred_muneca)
        escala = self.escala(landmarks)
        ancho = self.ancho_palma(landmarks)
        dif_escala = abs(escala - self.ultima_escala) / max(self.ultima_escala, 1e-5)
        dif_ancho = abs(ancho - self.ultimo_ancho_palma) / max(self.ultimo_ancho_palma, 1e-5)
        firma = self.firma(landmarks)
        dif_firma = sum(abs(a - b) for a, b in zip(firma, self.firma_palma)) / max(len(firma), 1)

        rapidez = math.hypot(*self.velocidad_centro)
        # Margen mayor para movimientos rapidos: evita perder la identidad
        # por un salto de posicion entre dos fotogramas.
        limite_centro = min(0.48, max(0.12,
            self.max_desplazamiento + rapidez * dt * 1.45))
        limite_muneca = min(0.56, max(0.15, limite_centro * 1.22))

        # La lateralidad es una condicion de identidad: una mano del lado
        # contrario no puede sustituir a la seleccionada.
        lado_compatible = not (self.lateralidad and lateralidad and
                               lateralidad != self.lateralidad)

        score = (0.32 * d_centro / limite_centro +
                 0.22 * d_muneca / limite_muneca +
                 0.10 * min(dif_escala, 1.5) +
                 0.10 * min(dif_ancho, 1.5) +
                 0.26 * min(dif_firma, 1.0))
        coincide = (lado_compatible and
                    d_centro <= limite_centro and
                    d_muneca <= limite_muneca and
                    dif_escala <= 0.78 and
                    dif_ancho <= 0.78 and
                    dif_firma <= 0.42)
        return score, coincide

    def guardar_referencia(self, resultado, indice, nueva_identidad=False):
        mano = resultado.hand_landmarks[indice]
        centro = self.centro(mano)
        muneca = self.muneca(mano)
        ahora = time.monotonic()

        if (not nueva_identidad and self.ultimo_centro is not None and
                self.ultimo_tiempo is not None):
            dt = max(ahora - self.ultimo_tiempo, 1 / 120)
            dx, dy = centro[0] - self.ultimo_centro[0], centro[1] - self.ultimo_centro[1]
            mx, my = muneca[0] - self.ultima_muneca[0], muneca[1] - self.ultima_muneca[1]
            vx = max(-4.0, min(4.0, dx / dt))
            vy = max(-4.0, min(4.0, dy / dt))
            vmx = max(-4.0, min(4.0, mx / dt))
            vmy = max(-4.0, min(4.0, my / dt))
            self.velocidad_centro = (0.35 * self.velocidad_centro[0] + 0.65 * vx,
                                     0.35 * self.velocidad_centro[1] + 0.65 * vy)
            self.velocidad_muneca = (0.35 * self.velocidad_muneca[0] + 0.65 * vmx,
                                     0.35 * self.velocidad_muneca[1] + 0.65 * vmy)
        else:
            self.velocidad_centro = (0.0, 0.0)
            self.velocidad_muneca = (0.0, 0.0)

        self.ultimo_centro = centro
        self.ultima_muneca = muneca
        escala = self.escala(mano)
        ancho = self.ancho_palma(mano)
        self.ultima_escala = escala if nueva_identidad or self.ultima_escala is None else 0.85 * self.ultima_escala + 0.15 * escala
        self.ultimo_ancho_palma = ancho if nueva_identidad or self.ultimo_ancho_palma is None else 0.85 * self.ultimo_ancho_palma + 0.15 * ancho
        if nueva_identidad or self.firma_palma is None:
            self.firma_palma = self.firma(mano)
        self.ultimo_tiempo = ahora
        self.indice_actual = indice
        self.ultima_mano = mano
        nuevo_lado = self.obtener_lateralidad(resultado, indice)
        if nueva_identidad or self.lateralidad is None:
            self.lateralidad = nuevo_lado

    def seleccionar_inicial(self, resultado, indice):
        self.seleccionada = True
        self.identidad_cambiada = True
        self.guardar_referencia(resultado, indice, nueva_identidad=True)
        self.tiempo_perdida = None
        self.esperando_reaparicion = False
        self.contador_gesto = 0
        self.candidato_inicio_centro = None
        self.candidato_inicio_lateralidad = None
        self.contador_reseleccion = 0
        self.centro_reseleccion = None
        self.lateralidad_reseleccion = None
        return indice

    def actualizar(self, resultado):
        manos = resultado.hand_landmarks or []
        self.indice_actual = None
        ahora = time.monotonic()
        manos_validas = [i for i, m in enumerate(manos) if self.geometria_valida(m)]

        if not self.seleccionada:
            candidatos = [i for i in manos_validas if self.palma_abierta(manos[i])]
            if len(candidatos) != 1:
                self.contador_gesto = 0
                self.candidato_inicio_centro = None
                return None
            i = candidatos[0]
            centro = self.centro(manos[i])
            lado = self.obtener_lateralidad(resultado, i)
            if self.candidato_inicio_centro is None or math.dist(centro, self.candidato_inicio_centro) > 0.10:
                self.candidato_inicio_centro = centro
                self.candidato_inicio_lateralidad = lado
                self.contador_gesto = 1
                return None
            self.contador_gesto += 1
            self.candidato_inicio_centro = (0.75 * self.candidato_inicio_centro[0] + 0.25 * centro[0],
                                            0.75 * self.candidato_inicio_centro[1] + 0.25 * centro[1])
            if self.contador_gesto >= self.detecciones_necesarias:
                return self.seleccionar_inicial(resultado, i)
            return None

        if not manos_validas:
            if self.tiempo_perdida is None:
                self.tiempo_perdida = ahora
            self.esperando_reaparicion = True
            return None

        # Se permite recuperar la identidad durante el margen configurado.
        # Despues de ese tiempo se conserva el bloqueo y se espera la tecla R.
        if (self.tiempo_perdida is not None and
                ahora - self.tiempo_perdida > self.tiempo_recuperacion):
            self.esperando_reaparicion = True
            return None

        candidatos = []
        for i in manos_validas:
            lado = self.obtener_lateralidad(resultado, i)
            score, coincide = self.puntuar_candidato(manos[i], lado, ahora)
            candidatos.append((score, coincide, i))
        # Si hay varias manos y alguna conserva la lateralidad inicial,
        # se prioriza esa familia antes de comparar posicion y proporciones.
        if len(candidatos) > 1 and self.lateralidad:
            del_mismo_lado = [c for c in candidatos
                              if self.obtener_lateralidad(resultado, c[2]) == self.lateralidad]
            if del_mismo_lado:
                candidatos = del_mismo_lado
        candidatos.sort(key=lambda x: x[0])
        mejor_score, coincide, indice = candidatos[0]

        if coincide and len(candidatos) > 1:
            segundo_score = candidatos[1][0]
            if segundo_score - mejor_score < 0.28:
                coincide = False

        # Recuperacion gradual: tras una perdida, una unica candidata del
        # mismo lado debe conservar la geometria de la palma durante varios
        # fotogramas. Esto tolera cambios de posicion sin aceptar un salto
        # aislado como si fuera la mano original.
        recuperacion_confirmada = False
        if (not coincide and self.tiempo_perdida is not None and
                ahora - self.tiempo_perdida >= 0.25 and len(candidatos) == 1):
            indice_candidato = candidatos[0][2]
            lado = self.obtener_lateralidad(resultado, indice_candidato)
            mano = manos[indice_candidato]
            lado_compatible = not (self.lateralidad and lado and lado != self.lateralidad)
            dif_escala = abs(self.escala(mano) - self.ultima_escala) / max(self.ultima_escala, 1e-5)
            dif_ancho = abs(self.ancho_palma(mano) - self.ultimo_ancho_palma) / max(self.ultimo_ancho_palma, 1e-5)
            firma_actual = self.firma(mano)
            dif_firma = sum(abs(a - b) for a, b in zip(firma_actual, self.firma_palma)) / max(len(self.firma_palma), 1)
            geometria_coincide = (lado_compatible and dif_escala <= 0.78 and
                                  dif_ancho <= 0.78 and dif_firma <= 0.42)
            centro_actual = self.centro(mano)
            if geometria_coincide:
                if (self.centro_reseleccion is None or
                        self.lateralidad_reseleccion != lado or
                        math.dist(centro_actual, self.centro_reseleccion) > 0.22):
                    self.contador_reseleccion = 1
                    self.centro_reseleccion = centro_actual
                    self.lateralidad_reseleccion = lado
                else:
                    self.contador_reseleccion += 1
                    self.centro_reseleccion = (
                        0.65 * self.centro_reseleccion[0] + 0.35 * centro_actual[0],
                        0.65 * self.centro_reseleccion[1] + 0.35 * centro_actual[1])
                recuperacion_confirmada = self.contador_reseleccion >= 3
            else:
                self.contador_reseleccion = 0
                self.centro_reseleccion = None
                self.lateralidad_reseleccion = None

        if coincide or recuperacion_confirmada:
            self.guardar_referencia(resultado, indice)
            self.tiempo_perdida = None
            self.esperando_reaparicion = False
            self.contador_reseleccion = 0
            self.centro_reseleccion = None
            self.lateralidad_reseleccion = None
            return indice

        if self.tiempo_perdida is None:
            self.tiempo_perdida = ahora
        self.esperando_reaparicion = True
        # Bloqueo estricto: ninguna mano nueva puede sustituir a la seleccionada.
        # Solo reiniciar() (tecla R) permite elegir una identidad diferente.
        return None
