# Clasificación y Agrupamiento Visual de Residuos

**Universidad Mayor de San Simón (UMSS) · Ingeniería de Sistemas · Ciencia de Datos y Machine Learning · Grupo 12**

Prototipo de visión por computadora entrenado **100 % desde cero** que identifica residuos domésticos en **10 categorías** (*Baterías, Biológico, Cartón, Ropa, Vidrio, Metal, Papel, Plástico, Zapatos y Otros residuos*) a partir de fotografías o cámara en vivo.

Combina dos enfoques sobre las mismas particiones auditadas (`8.558` entrenamiento, `1.842` validación y `1.840` prueba):
1. **Clasificación supervisada (`ObjectCNN` / Escenas):** Red neuronal convolucional propia en PyTorch ajustada con fotos exteriores de TACO (**75,8 %** de exactitud y **0,749** de F1 macro; **86,3 %** de precisión en predicciones aceptadas por umbral), con filtro de rechazo para escenas uniformes.
2. **Agrupamiento no supervisado (`PCA + K-means++`):** Extractor de descriptores de color HSV y gradientes de textura proyectado a 32 componentes principales con 30 grupos visuales (**30,3 %** de exactitud por mayoría de validación; ARI de **0,034**).

---

## Despliegue y Ejecución Rápida (Deploy)

El proyecto ofrece **dos modos de despliegue** según lo que se quiera revisar:

### Opción 1: Uso inmediato sin instalación ni servidor (100 % Offline)
Toda la inferencia (CNN de escenas, CNN inicial, PCA + K-means y filtro de variación) está compilada en JavaScript puro dentro de un *Web Worker* con los pesos embebidos en el propio archivo HTML:

1. Abre **[`avance2/interfaz.html`](avance2/interfaz.html)** directamente con doble clic en **Chrome, Edge o Firefox** (o [`CLASIFICADOR_RESIDUOS.html`](CLASIFICADOR_RESIDUOS.html) para la versión del primer avance).
2. Elige la pestaña **Avance 1 · Clasificación** o **Avance 2 · Comparación**.
3. Sube una fotografía (con opción de recorte manual) o pulsa **Usar cámara → Activar cámara** para analizar en tiempo real y **Fijar fotograma** para inspeccionar una toma.

> **Nota sobre la cámara:** Si algún navegador restringe el permiso de cámara al abrir el archivo con `file://`, levanta el servidor local de la Opción 2.

---

### Opción 2: Servidor Local + Laboratorio de Entrenamiento y Evaluación
Permite usar la cámara en un origen local seguro (`http://127.0.0.1:8765`), consultar todas las gráficas/métricas guardadas y **ejecutar entrenamientos reales en vivo** de la CNN y de K-means desde el navegador.

**Requisitos:** **Python 3.11 o 3.12** (entorno recomendado para PyTorch).

```powershell
# 1. Clonar la rama de la entrega final
git clone --branch ultimo-avance https://github.com/wen-droid/clasificadorDeBasura.git
cd clasificadorDeBasura

# 2. (Opcional pero recomendado) Crear y activar entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Instalar dependencias
python -m pip install -r avance2/requirements.txt

# 4. Iniciar y desplegar el servidor local
python avance2/prototipo.py
```

El comando abrirá automáticamente **`http://127.0.0.1:8765`** en tu navegador:
- En la pantalla principal tienes el **Reconocimiento y Comparación** con soporte completo de cámara.
- Haz clic arriba a la derecha en **«Entrenamiento y evaluación ↗»** (`http://127.0.0.1:8765/laboratorio`) para entrar al **Laboratorio**:
  - **Pestaña Evaluación:** Consulta de inmediato la *Corrida guardada de la entrega* (curvas de 20 épocas, matrices de confusión, diagramas de caja, inercia, silueta y ARI) o la *Última corrida local*.
  - **Pestaña Entrenamiento:** Ejecuta una corrida real de la **CNN de demostración** (`1.000` fotos de ajuste, `300` de validación y `1.840` de prueba) o de **K-means**, visualizando pérdidas e iteraciones en vivo. *(Nota: iniciar un entrenamiento nuevo requiere tener las imágenes originales en `data/archive/original/`, incluidas en el ZIP de entrega o descargables con los comandos de abajo).*

Opciones útiles del servidor:
```powershell
python avance2/prototipo.py --puerto 8766   # Cambiar puerto si el 8765 está ocupado
python avance2/prototipo.py --sin-abrir     # Iniciar sin abrir el navegador automáticamente
```

---

## Reproducir Entrenamientos y Exportación por Consola

Si obtuviste el proyecto desde GitHub sin el ZIP académico de imágenes, primero descarga y verifica los conjuntos originales (requiere `curl` y acceso a Kaggle/TACO):

```powershell
python -m pip install -r requirements.txt
python src/preparar_originales.py
python src/preparar_escenas.py --desde-manifiesto
```

### Comandos del Segundo Avance (`avance2/`)
```powershell
python avance2/entrenar.py agrupamiento     # Entrena las 3 variantes PCA + K-means
python avance2/entrenar.py cnn --epocas 20  # Entrena y evalúa la CNN de demostración
python avance2/evidencias.py                # Genera gráficas PNG y pruebas de control
python avance2/exportar_web.py              # Regenera avance2/interfaz.html autónomo
```

### Comandos del Primer Avance (`src/` y Google Colab)
```powershell
python src/preparar_originales.py --verificar
python src/objetos.py                       # Entrena ObjectCNN (40 épocas)
python src/escenas.py                       # Ajuste exterior con TACO -> models/escenas.pt
python src/export_web.py                    # Regenera CLASIFICADOR_RESIDUOS.html
python tests/verificar_html.py --solo-sinteticas  # Verifica paridad PyTorch vs JS (requiere Node.js 18+)
```
También puedes reproducir el flujo supervisado en la nube abriendo [`Clasificador_residuos_Colab.ipynb`](Clasificador_residuos_Colab.ipynb) en Google Colab conectado a Google Drive.

### Refinamiento con fotos locales
Las métricas guardadas están en [corrida 1](results/refinado_corrida1.json) y [corrida 2](results/refinado_corrida2.json). La exactitud en la prueba local pasó de 24/80 a 28/80. La mejora de 5 puntos quedó por debajo de los 10 exigidos, así que el prototipo conserva la CNN de escenas.

Para repetir la segunda corrida, se necesitan las imágenes originales de Garbage Classification V2, las fotos locales depuradas en `dataset_personal_ordenado/<clase>/` y las 80 fotos reservadas en `data/local/jhair/<clase>/` o en el manifiesto de prueba descrito en [src/locales.py](src/locales.py). GitHub incluye las métricas y los pesos publicados. Las fotos locales se requieren por separado.

Ejecuta estos comandos desde la raíz en una copia de trabajo. El refinamiento escribe `models/escenas_v2.pt` y `results/refinado.json`.

~~~powershell
python src/locales.py --dataset dataset_personal_ordenado
python src/refinar.py --dataset dataset_personal_ordenado --sin-taco --piso-f1 0.729
~~~

Para repetir la partición publicada, el primer comando debe mostrar 299 fotos de entrenamiento, 73 de validación y 80 de prueba. En los resultados de nuevas corridas, `accepted` y `correct_accepted` permiten calcular la cobertura y la exactitud entre predicciones aceptadas. Los JSON históricos del refinamiento conservan la exactitud y el F1 macro previos al rechazo.

La [ficha de defensa](entrega_final/ficha_defensa.md) reúne las cifras y el recorrido de demostración.

---

## Estructura Principal del Proyecto

| Ruta | Descripción |
| :--- | :--- |
| [`avance2/interfaz.html`](avance2/interfaz.html) | Aplicación web autónoma (sin conexión) con modo Avance 1 (CNN) y Avance 2 (CNN + K-means + controles). |
| [`avance2/prototipo.py`](avance2/prototipo.py) y [`laboratorio.html`](avance2/laboratorio.html) | Servidor local (`127.0.0.1:8765`) e interfaz interactiva de entrenamiento y evaluación en vivo. |
| [`avance2/entrenar.py`](avance2/entrenar.py) y [`agrupamiento.py`](avance2/agrupamiento.py) | Entrenamiento reproducible de la CNN de demostración y de PCA + K-means++ desde cero. |
| [`avance2/resultados/`](avance2/resultados/) | Métricas JSON, pesos de agrupamiento (`agrupamiento.pt`) y gráficas de convergencia, confusión e inercia. |
| [`avance2/README.md`](avance2/README.md) | Guía detallada de revisión paso a paso del segundo avance. |
| [`CLASIFICADOR_RESIDUOS.html`](CLASIFICADOR_RESIDUOS.html) | Prototipo web autónomo original entregado en el primer avance. |
| [`src/`](src/) y [`models/`](models/) | Arquitecturas CNN, preprocesamiento, auditoría `dHash` y checkpoints entrenados (`escenas.pt`, `objetos.pt`, `mejor_modelo.pt`). |

---

## Fuentes de Datos
- **[Garbage Classification V2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2)** (sumn2u, licencia MIT): 12.259 imágenes registradas en [`data/manifest.csv`](data/manifest.csv) (12.240 utilizadas tras aplicar las 19 exclusiones históricas de [`data/exclusiones_primer_avance.txt`](data/exclusiones_primer_avance.txt)).
- **[TACO — Trash Annotations in Context](https://github.com/pedropro/TACO)** (Proença & Simões, 2020): 204 fotografías exteriores registradas con sus cajas y licencias en [`data/taco/manifest.json`](data/taco/manifest.json).
