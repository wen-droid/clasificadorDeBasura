# FICHA MAESTRA DE DEFENSA (2 PÁGINAS) — GRUPO 12

**Proyecto:** Clasificación y agrupamiento visual de residuos domésticos  
**Materia:** Ciencia de Datos y Machine Learning · **Docente:** Lic. Patricia Erika Rodríguez Bilbao  
**Área:** Inteligencia Artificial / Machine Learning · **Subárea:** Visión por computadora (clasificación y agrupamiento de imágenes)

> **Regla para todo el grupo:** La docente elige a **cualquier integrante al azar** y encadena repreguntas (*¿cuántos datos?, ¿dónde está en el código?, ¿por qué ese parámetro?, ¿qué pasa si lo cambiamos?*). Nadie memoriza definiciones vacías: todos dominan los números reales y los límites honestos del proyecto.

---

## 1. NÚMEROS EXACTOS QUE TODOS DEBEN SABER DE MEMORIA

### A. Conjuntos de datos y particiones
* **Garbage Classification V2 (interno):** `12.259` archivos auditados en `data/manifest.csv`. Se mantienen `19` exclusiones históricas de baterías (`data/exclusiones_primer_avance.txt`), quedando **`12.240` imágenes útiles** en 10 clases, agrupadas por similitud perceptual (`dHash` 64 bits, distancia Hamming $\le 6$, semilla `42`):
  * **Entrenamiento:** `8.558` (70 %) · **Validación:** `1.842` (15 %) · **Prueba ciega:** `1.840` (15 %).
  * *(Nota sobre 1.843 vs 1.840)*: La primera evaluación histórica (`metricas.json`) midió `1.843` fotos porque incluía 3 baterías que luego faltaron en la copia común; todas las comparaciones posteriores se unificaron sobre las **mismas `1.840` imágenes**.
* **Subconjunto CNN de demostración (`avance2/entrenar.py`):** Muestra estratificada proporcional de **`1.000` fotos de ajuste** y **`300` de validación**, evaluada sobre las **mismas `1.840` de prueba** para poder correr en vivo en minutos.
* **TACO (escenas exteriores):** `204` fotos separadas por lote de captura (`batch_8` reservado para demo), generando **`324` vistas** (`269` train, `25` val, `30` test).
* **Fotos locales del equipo:** De 567 imágenes se apartaron 107 copias exactas de Kaggle y 7 miniaturas. De las 453 restantes se excluyeron 81 por similitud con la prueba local. Se usaron 299 para entrenamiento y 73 para validación, con 80 fotos reservadas por separado. Una auditoría posterior detectó siete coincidencias aproximadas con Kaggle, cuatro con imágenes de su partición de prueba. Esta limitación afecta la interpretación de las métricas internas del refinamiento.
* **Decisión del último avance:** La [segunda corrida](../results/refinado_corrida2.json) obtuvo 28 de 80 aciertos locales frente a 24 de 80 de la CNN de escenas. La mejora de 5 puntos quedó por debajo del mínimo de 10, por lo que se conservó el modelo de escenas en el prototipo.

### B. Comparación Directa de Modelos sobre las mismas 1.840 fotos (`comparacion_modelos.json`)
| Modelo | Paradigma | Datos ajuste | Épocas / Iter. | Exactitud | F1 Macro | Observación clave |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Referencia constante (*Ropa*)** | Base ingenua | 8.558 | — | **15,4 %** | 0,027 | Clase más frecuente (`284/1840`). |
| **PCA(32) + K-means++ (`rgb_10`)** | No supervisado | 8.558 | 3 rein. × 35 it. | **22,7 %** | 0,153 | Píxeles $8\times8$ (192 dim). Silueta `0,117`, ARI `0,046`. |
| **PCA(32) + K-means++ (`textura_10`)** | No supervisado | 8.558 | 3 rein. × 35 it. | **25,1 %** | 0,172 | HSV + gradientes $64\times64$ (290 dim). Inercia `5,393`. |
| **PCA(32) + K-means++ (`textura_30`)** | **No sup. (Prototipo)** | 8.558 | 3 rein. × 35 it. | **30,3 %** | **0,237** | Inercia `4,265`, Silueta `0,076`, ARI `0,034`. **0 aciertos en Biológico y Otros**. |
| **ObjectCNN Demo** | DL supervisado | 1.000 | 20 (**ép. 16**) · lote 64 | **53,0 %** | **0,500** | `16` iter/época. Muestra el costo de entrenar con pocos datos. |
| **ResiduoCNN Inicial** | DL supervisado | 8.558 | 50 (**ép. 47**) · lote 32 | **65,6 %** | **0,643** | `151.674` parám., sin BatchNorm. `89` falsos zapatos. |
| **ObjectCNN Objetos** | DL supervisado | 8.558 | 40 (**ép. 38**) · lote 96 | **78,4 %** | **0,772** | 4 bloques + BatchNorm + espejo en inferencia. `44` falsos zapatos. |
| **ObjectCNN Escenas (Oficial)** | **DL sup. (Prototipo)** | 8.558 + TACO | 12 (**ép. 2**) · lote 96 | **75,8 %** | **0,749** | Compromiso: cede `2,6` pts internos para bajar falsos zapatos a **`32`**. |
| **ObjectCNN Escenas + Umbrales** | DL selectivo | — | Cobertura **78,4 %** | **86,3 %** *(acept.)* | **0,732** | Acepta `1.442/1.840` (`67,6 %` si rechazo = error). Falsos cartones: `61 → 23`. |

---

## 2. MAPA DEL CÓDIGO Y DEMOSTRACIÓN EN VIVO (3 PASOS)

1. **Dónde está cada entrenamiento en el código:**
   * **Preprocesamiento $96\times96$ y CNN inicial:** `src/common.py` (líneas 30–52) y `src/train.py` (líneas 47–122).
   * **Arquitectura `ObjectCNN` (6 convoluciones + BatchNorm + espejo) y umbrales:** `src/objetos.py` (líneas 19–73 y 76–115).
   * **Ajuste fino `72 internas + 24 TACO` (`escenas.pt`):** `src/escenas.py` (líneas 83–111).
   * **CNN de demostración (1.000 fotos, 20 épocas):** `avance2/entrenar.py`, función `prueba_cnn` (líneas 122–170; bucle de lotes y `loss.backward()` en **líneas 143–156**).
   * **Descriptores HSV/gradientes, PCA (`eigh`) y K-means++ desde cero:** `avance2/agrupamiento.py`, funciones `descriptor` (líneas 7–24) y `fit` (**líneas 35–68**).
   * **Filtro de variación (`< 0,015`) y encuadre central de cámara (60 %):** `avance2/evidencias.py` (líneas 18–23) y `avance2/reconocimiento_web.js` (`cameraRect`, `toggleCenterGuide`, `cropFrozenFrame`).
2. **Cómo mostrar el proyecto en vivo:**
   * **Reconocimiento sin conexión:** Abrir `avance2/interfaz.html` → pestaña **Avance 2 · Comparación** → probar foto subida, control uniforme (*Escena con poca variación*) y cámara con **Encuadre central** y **Fijar fotograma**.
   * **Entrenamiento y curvas:** Ejecutar `python avance2/prototipo.py` → abrir **Entrenamiento y evaluación ↗** (`/laboratorio`) → mostrar en *Evaluación* la `Corrida guardada de la entrega` (20 épocas, elección de época 16; K-means 3 variantes) o lanzar 2 épocas en *Entrenamiento* (si están los originales en `data/archive/original/`).

---

## 3. PREGUNTAS CLAVE DE LA DOCENTE Y RESPUESTAS BLINDADAS

### Teoría conectada al proyecto (Diapositivas 1.9 Deep Learning y 1.10 No Supervisado)
* **¿Diferencia entre ML clásico y Deep Learning en este proyecto?** En K-means (no supervisado clásico) tuvimos que diseñar manualmente el extractor de características (290 histogramas de color HSV, brillo y gradientes) y reducir con PCA; en cambio, `ObjectCNN` (Deep Learning) aprende jerárquicamente sus propios filtros espaciales desde los píxeles $96\times96$ mediante retropropagación del error.
* **¿Qué funciones de activación usan y qué es el desvanecimiento del gradiente?** Usamos **ReLU** ($\max(0,x)$) tras cada convolución/BatchNorm porque mantiene derivada `1` en valores positivos evitando la saturación y el **desvanecimiento del gradiente** que sufren sigmoide o $\tanh$ en capas profundas, y **Softmax** en la salida para convertir los 10 logits en puntuaciones que suman 1. *(RNN/LSTM resuelven secuencias temporales mitigando el desvanecimiento con compuertas; aquí no se usan porque nuestras entradas son imágenes estáticas espaciales, donde corresponde una CNN).*
* **¿Diferencia entre K-means y Clustering Jerárquico, y qué miden las distancias intra/inter-cluster?** K-means particiona en $k$ grupos prefijados minimizando la **inercia** (distancia cuadrática media **intra-cluster** punto–centroide), mientras que el clustering jerárquico construye un árbol anidado (dendrograma) fusionando o dividiendo grupos según criterios de enlace sin fijar $k$ de entrada. La **Silueta** combina ambas distancias: compara la cohesión **intra-cluster** $a(i)$ contra la separación **inter-cluster** al grupo vecino más cercano $b(i)$.

### Defensa metodológica y honestidad sobre limitaciones (Repreguntas de la Ingeniera)
* **¿Por qué eligieron la época 16 en la CNN demo si la curva oscila (pico en época 14) y en la 20 el F1 es 0,501?** Porque fijamos antes de entrenar el criterio objetivo de **mínima pérdida de entropía cruzada en validación**, que se alcanzó en la época 16 (`1,434`). Con solo 300 fotos de validación la curva presenta ruido (como el pico de `2,455` en la época 14), pero el repunte de la pérdida de validación entre las épocas 16 y 20 (`1,434 → 1,817 → 1,505`) mientras la pérdida de entrenamiento sigue bajando (`0,884 → 0,796`) muestra **indicios de sobreajuste**.
* **¿El ajuste con TACO resolvió el reconocimiento en exteriores?** **No por completo, y lo reportamos con rigor:** subió de `3/30` a `5/30` vistas (`16,7 %`), lo cual sigue por debajo de predecir siempre la clase mayoritaria de ese subconjunto (*Plástico*, `16/30 = 53,3 %`). Además, cedió `2,6` puntos en prueba interna (`78,4 % → 75,8 %`). Se adoptó como **compromiso** porque redujo los falsos zapatos internos de `44` a `32` (`89` en la CNN inicial).
* **¿Por qué K-means sube a 30,3 % con $k=30$ pero decimos que no resuelve el problema?** Al pasar de $k=10$ a $k=30$ baja la inercia (`5,393 → 4,265`) y fragmentos locales recuperan mejor etiquetas frecuentes, pero la **Silueta cae (`0,117 → 0,076`)**, el **ARI sigue casi en cero (`0,034`)** y clases enteras como **Biológico y Otros residuos quedan con 0 aciertos** porque ningún grupo las tiene como mayoría en validación: agrupar por color/textura mezcla materiales distintos.
* **¿Qué límites tienen los umbrales y el filtro de variación (`0,015`)?** Seis de diez umbrales quedaron en el piso `0,50`, mientras *Metal* exigió `0,80` (subiendo su precisión a `82,8 %` a costa de bajar su sensibilidad a `34,3 %`). El filtro `std < 0,015` detiene fondos casi lisos sin afectar las `1.840` fotos internas, pero solo actúa en modo *Avance 2* y no reemplaza un detector de objetos sobre mesas con textura; por eso añadimos el **encuadre central en cámara** para evitar que el fondo domine el cuadro $96\times96$.
