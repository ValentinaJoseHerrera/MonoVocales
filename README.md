# MonoVocales

**Sistema de reconocimiento de vocales mediante señas de Lengua de Señas Mexicana (LSM).**

## Descripción

MonoVocales es un proyecto desarrollado en Python que utiliza visión por computadora para identificar las cinco vocales (A, E, I, O, U) a partir de las posiciones y movimientos de la mano.

El sistema utiliza una cámara para detectar los puntos de referencia de la mano y analizar sus coordenadas espaciales. A través de estos datos, realiza comparaciones con patrones previamente registrados para reconocer la vocal representada.

El proyecto integra herramientas de programación, procesamiento de imágenes y conceptos matemáticos de cálculo vectorial.

## Objetivo

Desarrollar una aplicación capaz de reconocer las cinco vocales mediante configuraciones manuales de la Lengua de Señas Mexicana, utilizando visión por computadora y fundamentos de cálculo vectorial.

## Características principales

- Reconocimiento de las vocales A, E, I, O y U.
- Detección de la mano mediante la cámara.
- Identificación de puntos de referencia de la mano.
- Análisis de coordenadas en los ejes X, Y y Z.
- Procesamiento de posiciones y movimientos mediante vectores.
- Comparación de las posiciones detectadas con patrones registrados.
- Selección y bloqueo de una mano para el seguimiento.
- Visualización de información y resultados en tiempo real.

## Tecnologías utilizadas

- **Python:** lenguaje de programación principal.
- **OpenCV:** captura de video y procesamiento de imágenes.
- **MediaPipe:** detección y seguimiento de puntos de referencia de la mano.
- **Cálculo vectorial:** fundamento matemático para analizar posiciones, desplazamientos y movimientos.

## Requisitos

Para ejecutar el proyecto se necesita:

- Computadora con Python instalado.
- Cámara web funcional.
- Conexión a internet para instalar las dependencias.
- Archivos del proyecto ubicados dentro de la misma carpeta.

### Bibliotecas necesarias

Las dependencias de Python se encuentran en `requirements.txt`.
Para instalarlas tienes que:
- Abre la carpeta MonoVocales.
- Haz clic derecho en un espacio vacío.
- Selecciona Abrir en Terminal.
- Despues coloca

```bash
pip install -r requirements.txt
```
Y listo, las librerias necesarias, las cuales no estan integradas en python, se descargaran.

### Instalación y ejecución

- Descargar los archivos.
- Verificar que los archivos: MonoVocales, datos_distancia, datos_mano, datos_vocales, hand_landmarker y seleccionar_mano dentro de la misma carpeta.
- Instalar las librerias indicadas.

## Fundamento matemático

MonoVocales utiliza conceptos de cálculo vectorial para representar y analizar las posiciones de los puntos de la mano en un espacio tridimensional.

Se consideran las coordenadas X, Y y Z para representar la ubicación de los puntos detectados. A partir de ellas se pueden analizar desplazamientos, magnitudes y cambios de posición.

Estos datos permiten estudiar la configuración y el movimiento de la mano durante el reconocimiento de las vocales.

## Evidencias del funcionamiento

En esta sección se presentan capturas de pantalla de la aplicación durante su ejecución.

![Interfaz de MonoVocales](Capturas/interfazA.png)
![Interfaz de MonoVocales](Capturas/interfazE.png)
![Interfaz de MonoVocales](Capturas/interfazI.png)
![Interfaz de MonoVocales](Capturas/interfazO.png)
![Interfaz de MonoVocales](Capturas/interfazU.png)

## Documentación

La memoria técnica del proyecto contiene información sobre su desarrollo, funcionamiento, fundamentos matemáticos, herramientas utilizadas y resultados obtenidos.

Consultar la carpeta `Memoria-Tecnica` para conocer la documentación completa.

## Autores

Proyecto desarrollado por:
- Carrizosa Matías Oscar
- Enríquez Velasco Elizabeth
- Gómez Diego Jeremy
- José Herrera Valentina
- Triana Domínguez Grissel Iliana 

## Licencia

Este proyecto se distribuye bajo la licencia indicada en el archivo `LICENSE`.
