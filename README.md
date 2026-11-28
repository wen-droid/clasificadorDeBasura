# Clasificador de residuos

Proyecto de Machine Learning de la Universidad Mayor de San Simón. El prototipo clasifica imágenes en diez categorías, entre ellas Orgánico, Zapatos, Ropa, Vidrio y Plástico.

## Probar el prototipo

Descarga [CLASIFICADOR_RESIDUOS.html](CLASIFICADOR_RESIDUOS.html), ábrelo en Chrome, Edge o Firefox y selecciona **Subir imagen**. El archivo incluye los pesos y ejecuta la clasificación en el navegador.

## Revisar el trabajo

- [Informe del primer avance en APA 7](informe/Informe_primer_avance_APA.docx)
- [Código de entrenamiento y exportación](src/)
- [Pesos entrenados](models/)
- [Comparación del modelo con fondos y el del primer avance](results/fondos.json)
- [Métricas del primer avance](results/escenas.json) y [sus cuatro pruebas en Edge](results/prueba_capturas.json)
- [Paquete de trabajo del equipo](Clasificador_residuos_equipo.zip)

## Resultados previos al localizador

Para el experimento anterior se exportó la época 12 de la variante inicial. Estos son aciertos de la categoría con mayor puntuación, incluidos los que el prototipo presenta como «Posible».

| Imágenes evaluadas | Primer avance | Segunda entrega |
| --- | ---: | ---: |
| TACO, fotos completas de prueba | 33/113 (29,2 %) | 74/113 (65,5 %) |
| TACO, recortes de las fotos de prueba | 219/766 (28,6 %) | 398/766 (52,0 %) |
| Lote adicional, fotos completas | 15/31 (48,4 %) | 15/31 (48,4 %) |
| Lote adicional, recortes | 76/347 (21,9 %) | 128/347 (36,9 %) |
| Dataset original, diez categorías | 1.395/1.840 (75,8 %) | 1.364/1.840 (74,1 %) |

De las 113 escenas completas de prueba, 95 muestran plástico y los 74 aciertos del modelo nuevo corresponden a esa categoría. El promedio de recuperación de las siete categorías presentes pasó de 12,0 % a 11,1 %. La mejora más consistente aparece al encuadrar el residuo. Varios recortes pueden proceder de una misma foto. En el conjunto original se reconocieron 165 de 218 zapatos, frente a 169 antes, y los falsos positivos de zapatos bajaron de 32 a 29.

## Repetir el entrenamiento

Para repetir el ajuste de la segunda entrega se necesitan el modelo de partida `models/escenas.pt`, las diez carpetas de Garbage Classification V2 en `data/archive/data/`, y las 1.500 fotos de TACO en `data/archive/data_basuraConFondos/batch_1/` hasta `batch_15/`. Conserva los nombres originales. Los dos manifiestos bajo `data/` registran las particiones del primer avance. La preparación verifica la huella del índice oficial de TACO.

Desde la raíz del proyecto, ejecuta lo siguiente en PowerShell con Python y Node.js disponibles.

```powershell
python -m pip install -r requirements.txt
curl.exe --fail --location --output data/taco/annotations.json https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json
python src/preparar_fondos.py
python src/fondos.py
New-Item -ItemType Directory -Force data/fashion | Out-Null
curl.exe --fail --location --output data/fashion/train-images-idx3-ubyte.gz https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz
curl.exe --fail --location --output data/fashion/train-labels-idx1-ubyte.gz https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz
python src/entrenar_camara.py
python src/localizador.py
# Con los objetos RGBA locales de la sección siguiente:
python src/entrenar_correcciones.py
python src/export_web.py
python tests/verificar_html.py
```

Se comparan dos ajustes de 16 épocas que parten de los pesos del primer avance. Ambos mezclan fotos originales, escenas completas de una sola categoría anotada y recortes con margen. La segunda variante equilibra la frecuencia de las categorías y añade encuadres más amplios que conservan el fondo. Se descartan esos encuadres si se solapan con otro material anotado. En validación también se compara el promedio de los pesos de ambas variantes, que se puede ejecutar como una sola CNN. La selección usa validación y considera tanto los aciertos globales como la recuperación media por categoría y el F1 de las imágenes originales. Los recortes de una misma foto quedan en el mismo conjunto. Se usan los lotes 5 y 13 para validación, 9, 10 y 15 para prueba, y el lote 8 para una comprobación adicional después de elegir el modelo. La foto de demostración `batch_8/000007.jpg` se excluye también de esa comprobación, al igual que las imágenes detectadas como repetidas o casi idénticas con una huella visual. El resto de los lotes se usa para entrenamiento. El lote 15 permite evaluar por separado fotos de un lote nuevo respecto al primer avance.

El modelo elige una de diez categorías por imagen. El localizador estima la posición del residuo principal. Una imagen con varios objetos puede producir una predicción ambigua. El resultado puede llevar «Posible» según el umbral de su categoría.

Para regenerar el HTML con los pesos guardados, basta con ejecutar `python src/export_web.py` después de instalar las dependencias. Para reproducir previamente los pesos del primer avance, coloca además las imágenes del subconjunto histórico de TACO en `data/taco/images/` y ejecuta `python src/objetos.py` y `python src/escenas.py`, en ese orden.

## Reconocimiento con cámara o archivo

Selecciona una foto o pulsa **Tomar fotografía** y después **Clasificar residuo**. La vista previa conserva la foto completa. El modelo estima la posición y el tamaño del residuo con una regresión entrenada sobre cajas de TACO. El navegador combina la predicción de esa región con la predicción global usando el peso seleccionado en validación. La calibración emplea fotos de validación de ambas fuentes.

El ajuste del clasificador parte de los pesos propios del proyecto. Incluye fotografías originales de residuos, envoltorios que TACO etiqueta como plástico y productos de Fashion-MNIST superpuestos sobre texturas del conjunto de entrenamiento. La clase de calzado incluye sandalias, zapatillas y botas. El ajuste posterior incorpora tres objetos etiquetados por el equipo, descritos abajo. [Fuente de Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)

- [Validación y prueba del clasificador](results/camara.json)
- [Prueba de la selección automática](results/localizador.json)
- [Resultados sobre la vista previa de las tres capturas](results/prueba_automatica.json)

La versión automática acertó 90/113 fotos completas de prueba, frente a 74/113 con la versión previa al ajuste. En el lote adicional acertó 17/31 frente a 15/31, y en el conjunto original 1.370/1.840 frente a 1.364/1.840. La validación seleccionó un 85 % de peso para la foto completa y un 15 % para la región. La coincidencia media de la caja estimada con la anotada (IoU) fue de 0,106 en prueba. En las tres vistas enviadas por el equipo, Edge mostró «Posible plástico» para el botellón y la chancla y «Cartón» para el envoltorio.

## Correcciones de cámara

La capa final aprende de objetos PNG con fondo transparente: una sandalia en `data/correcciones/zapatos/`, una figura en `data/correcciones/plastico/` y una hoja en `data/correcciones/papel/`. Para repetir el entrenamiento se necesitan estos tres archivos locales. El HTML y el ZIP del equipo incluyen los pesos aprendidos. Basta abrir el HTML para usarlo.

Se generaron 2.400 composiciones de los tres objetos con cambios de fondo, escala, posición, orientación y luz. Se ajustó una capa residual usando también imágenes del dataset original y TACO. El localizador siguió funcionando automáticamente. En Edge, las tres capturas que aportaron los objetos dieron **Zapatos**, **Plástico** y **Posible papel**. El botellón dio **Posible plástico**. Otra vista de la chancla y una figura diferente siguieron dando **Posible plástico** y **Posible cartón**, respectivamente.

En las pruebas separadas, los aciertos del dataset original pasaron de 1.370 a 1.377 sobre 1.840 fotos. En escenas completas con fondo pasaron de 90 a 89 sobre 113. [Comparación de la prueba](results/correcciones.json) y [pruebas en Edge](results/prueba_correcciones.json).
