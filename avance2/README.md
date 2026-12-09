# Entrega del segundo avance de clasificación visual de residuos

**Grupo 12 · Universidad Mayor de San Simón · Ciencia de Datos y Machine Learning**

Esta entrega reúne un prototipo de reconocimiento, un laboratorio que permite entrenar y evaluar desde la interfaz y las evidencias de los experimentos. El reconocimiento conserva la CNN de escenas del primer avance. El segundo añade el agrupamiento no supervisado con PCA y K-means y una corrida real de demostración de la CNN.

## Empezar la revisión

```text
git clone --branch ultimo-avance https://github.com/wen-droid/clasificadorDeBasura.git
cd clasificadorDeBasura
```

| Quiero revisar | Qué abrir |
| --- | --- |
| Reconocimiento de fotos y cámara | [interfaz.html](interfaz.html), descargado y abierto en el navegador |
| Entrenamiento y métricas en la interfaz | [Laboratorio local](#abrir-el-laboratorio-de-entrenamiento-y-evaluación) |
| Historial, gráficos y matrices | [Carpeta de resultados](resultados/) |
| Repetir los experimentos | [Preparación de datos y comandos](#datos-y-reproducción) |

### Resultados de referencia

| Experimento | Resultado sobre 1.840 imágenes internas de prueba |
| --- | --- |
| CNN de escenas | 75,8 % de exactitud y 0,749 de F1 macro antes del umbral |
| CNN de demostración | 53,0 % de exactitud y 0,500 de F1 macro. Época 16 seleccionada de 20 |
| PCA y K-means con 30 grupos | 30,3 % al traducir los grupos por mayoría de validación. ARI de 0,034 |

La CNN de demostración actualiza sus pesos con 1.000 fotos y usa otras 300 para validación. En K-means, la etiqueta asociada a un grupo describe su mayoría de validación.

## Reconocer residuos sin instalar nada

Abre [interfaz.html](interfaz.html) en Chrome, Edge o Firefox. El archivo incluye los pesos y ejecuta ambos modos de reconocimiento dentro del navegador, sin conexión.

1. Selecciona **Avance 1 · Clasificación** para ver la predicción de la CNN de escenas y sus puntuaciones.
2. Selecciona **Avance 2 · Comparación** para ver además la CNN inicial, el grupo de K-means y su clase de referencia en validación. Los fondos de muy poca variación se marcan como tales.
3. Usa **Subir imagen** o abre **Usar cámara** y pulsa **Activar cámara**. La predicción se actualiza en vivo. **Fijar fotograma** pausa la vista para revisar un resultado y **Volver en vivo** reanuda el análisis. **Apagar cámara** libera el dispositivo.

Si el navegador no da acceso a la cámara desde un archivo, abre el enlace local con el procedimiento de abajo. También puedes subir una imagen sin usar la cámara.

## Abrir el laboratorio de entrenamiento y evaluación

Desde la carpeta principal del proyecto, con Python 3.11 o superior:

```powershell
python -m pip install -r avance2/requirements.txt
python avance2/prototipo.py
```

El programa abre `http://127.0.0.1:8765`. Selecciona **Entrenamiento y evaluación** para entrar al laboratorio. Con `--sin-abrir` se puede abrir manualmente y con `--puerto 8766` se puede elegir otro puerto. Para apagar el servidor, pulsa Ctrl+C en la terminal.

| Vista | Qué mostrar en la defensa |
| --- | --- |
| **Reconocimiento** | Sube una imagen o activa la cámara. Puedes analizar un fotograma o marcar reconocimiento continuo. Compara la CNN inicial, la CNN de escenas y el grupo asignado. K-means presenta la clase mayoritaria de validación como una referencia descriptiva. |
| **Entrenamiento** | Inicia una corrida real de la CNN con 1.000 imágenes de ajuste y 300 de validación o ejecuta K-means. El progreso muestra épocas y pérdidas para la CNN e iteraciones e inercia para K-means. Para ver una ejecución breve, selecciona una a tres épocas. |
| **Evaluación** | Abre **Corrida guardada de la entrega** para mostrar las 20 épocas, las métricas, las matrices y los casos medidos. Cambia a **Última corrida local** para ver la evaluación de una nueva ejecución. |

### Demostración solicitada en la revisión

1. Abre **Entrenamiento → CNN de demostración** y ejecuta una corrida breve de dos épocas para mostrar la carga y la pérdida de entrenamiento y de validación. Se cargan 1.000 fotos de ajuste, 300 de validación y 1.840 reservadas para prueba. Únicamente las de ajuste actualizan los pesos.
2. En **Evaluación → CNN supervisada → Última corrida local**, muestra los parámetros, la matriz de confusión, la exactitud, la sensibilidad, la precisión, F1, el diagrama de caja y el error por clase de esa ejecución.
3. Cambia a **Corrida guardada de la entrega** para mostrar las 20 épocas y la selección de la época 16. El diagrama de caja de esa vista corresponde a la **CNN de escenas** y aparece identificado así.

## Datos y reproducción

El código usa los originales, manifiestos, código común y pesos históricos del primer avance. Funciona con `avance2` dentro de la raíz del repositorio y en la estructura local del equipo, junto a `avance1/clasificadorDeBasura`. Para otras ubicaciones, fija `$env:AVANCE1_DIR` en PowerShell.

El repositorio incluye los manifiestos y las imágenes de evidencia. El reconocimiento y la consulta de la corrida guardada están disponibles sin descargar los conjuntos de entrenamiento. Para ejecutar un entrenamiento nuevo, prepara los originales de [Garbage Classification V2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) con `python src/preparar_originales.py` después de instalar las dependencias. El código usa las 19 exclusiones históricas y las particiones fijas del manifiesto. Para regenerar también las evidencias externas, descarga el subconjunto de [TACO](https://github.com/pedropro/TACO) con `python src/preparar_escenas.py --desde-manifiesto`. Los comandos de descarga requieren curl.

```powershell
python avance2/entrenar.py agrupamiento
python avance2/entrenar.py cnn
python avance2/evidencias.py
python avance2/exportar_web.py
```

Los primeros tres comandos regeneran las evidencias de `resultados/`. El último incorpora el agrupamiento publicado al HTML. Puedes pasar `--salida RUTA` a `entrenar.py` para guardar una corrida aparte. El laboratorio conserva las corridas nuevas en `resultados_locales/`.

- `resultados/cnn.json` contiene los conteos, las curvas por época, las métricas por clase, las matrices y los candidatos de umbral.
- `resultados/agrupamiento.json` contiene las tres variantes, las curvas de inercia, la silueta, el índice Rand ajustado y las tablas por grupo.
- `resultados/casos.json` y `resultados/filtro.json` registran pruebas con fotos internas y externas, y fondos uniformes sintéticos.
- `resultados/dispersion_cnn.json` conserva los cuartiles y los conteos usados para el diagrama de caja de puntajes y el gráfico de error por clase.
- El documento **informe 2avance y primero oficial.docx** acompaña la entrega e integra los resultados y listados de código de ambos avances.

Para reproducir físicamente las dos observaciones de la defensa, captura una chompa y una manzana sobre una mesa. Guarda también una toma de cartón y una de la mesa vacía con la misma luz. Anota la predicción inicial, la decisión de la CNN de escenas y el grupo que devuelve K-means. Las evidencias incluidas identifican por separado las observaciones de defensa y las pruebas realizadas con las fotos disponibles.
