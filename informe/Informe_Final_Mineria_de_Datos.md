# Detección temprana de la insatisfacción del cliente en un *marketplace* de comercio electrónico

### Modelo de clasificación binaria sobre el Olist Brazilian E-Commerce Public Dataset

**Trabajo Práctico Integrador**
**Minería de Datos y Aprendizaje Automático** — Universidad Nacional de La Plata

**Grupo C — Integrantes**

- Vivas Escobar, Cinthia (Legajo 18430/9)
- Bailon Trujillo, Carolina (Legajo 17828/5)

**Año:** 2026

---

## Resumen

En este trabajo armamos y evaluamos un modelo de clasificación binaria para anticipar si un cliente de Olist, un marketplace brasileño, va a quedar insatisfecho con su pedido (reseña de 1 a 3 estrellas) antes de que responda la encuesta de satisfacción. A partir de las tablas del dataset construimos una base de 95.603 pedidos entregados con reseña, una fila por pedido, con 21,0 % de clientes insatisfechos. La decisión que más condicionó el trabajo fue fijar un momento de predicción (lo que ocurra primero entre la entrega y la fecha estimada) y calcular todas las variables con la información disponible hasta ese día, para no filtrar información del futuro.

En el análisis exploratorio el atraso en la entrega apareció como el factor más fuerte: 73,5 % de insatisfechos en los pedidos atrasados contra 17,3 % en los que llegaron a tiempo. Los pedidos con más de un vendedor, producto o ítem también tienen más insatisfacción, aun cuando llegan a tiempo. Comparamos Regresión Logística, Árbol de Decisión, Random Forest y XGBoost con 21 configuraciones de hiperparámetros y validación cruzada temporal, usando pesos de clase y ajustando el umbral de decisión. En el período de prueba (junio a agosto de 2018) los cuatro modelos duplican al azar en PR-AUC (alrededor de 0,35 contra 0,166), con ROC-AUC entre 0,656 y 0,673, y con el umbral ajustado detectan entre el 74 % y el 83 % de los insatisfechos. Las diferencias entre técnicas fueron más chicas que la variación entre períodos. También encontramos que en el período de prueba hubo muchas menos entregas tardías, lo que explica que el rendimiento baje respecto de la validación.

---

## Índice

1. Introducción
2. Descripción y abstracción de los datos
3. Preparación y transformación de los datos
4. Análisis exploratorio de datos (EDA)
5. Preprocesamiento para el modelado
6. Modelado y evaluación
7. Comparación de técnicas y discusión
8. Conclusiones
9. Limitaciones y trabajo futuro
10. Referencias y fuentes
11. Uso de herramientas de IA generativa

Anexo A, Notebooks y reproducibilidad
Anexo B, Correspondencia con los incisos del enunciado

---

## 1. Introducción

### 1.1 Contexto del problema

En un marketplace, buena parte de la reputación se juega después de la compra: si el pedido llega en término, si el producto llega bien y si vendedor y transportista se coordinan. Una reseña negativa suele significar un cliente que no vuelve y, además, la leen los próximos compradores. Si la plataforma pudiera detectar antes qué pedidos tienen más riesgo, podría hacer algo a tiempo (mandar un mensaje de seguimiento, ofrecer un cupón, derivar el caso a atención al cliente) antes de que el cliente califique.

### 1.2 Procedencia de los datos

Usamos el Olist Brazilian E-Commerce Public Dataset, publicado en Kaggle por Olist, la mayor tienda por departamentos de los *marketplaces* brasileños. Contiene información real y anonimizada de unos 100.000 pedidos realizados entre 2016 y 2018, distribuida en varias tablas relacionadas (pedidos, ítems, pagos, reseñas, clientes, productos, vendedores y geolocalización).

### 1.3 Objetivo general

Construir y evaluar un modelo de clasificación binaria capaz de predecir de forma temprana la insatisfacción de los compradores a partir de las características de la transacción, los tiempos logísticos y el historial del vendedor, con la siguiente variable objetivo:

- insatisfecho = 1 si la puntuación de la reseña (`review_score`) es 1, 2 o 3;
- insatisfecho = 0 si la puntuación es 4 o 5.

### 1.4 Aspectos estudiados

Seguimos las etapas de CRISP-DM y del proceso KDD vistos en la Clase 2 (comprensión del negocio y de los datos, preparación, modelado y evaluación). Concretamente, trabajamos sobre:

- la integración de las tablas relacionales en una única base con un pedido por fila y la definición de un momento de predicción sin fuga de información;
- las características de cada variable y su relación con la insatisfacción (EDA);
- el tratamiento de valores faltantes e inválidos, la transformación y codificación de variables, la selección de características y el desbalance de clases;
- la comparación de cuatro técnicas de clasificación con al menos cinco configuraciones de hiperparámetros cada una, evaluadas con las métricas vistas en el curso.

---

## 2. Descripción y abstracción de los datos

### 2.1 Tablas originales

El dataset es relacional: cada tabla tiene una granularidad distinta y se vincula con las demás mediante identificadores (`order_id`, `customer_id`, `product_id`, `seller_id`).

| Tabla | Filas | Columnas | Granularidad | Contenido |
|---|---:|---:|---|---|
| `olist_orders_dataset` | 99.441 | 8 | pedido | Estado y fechas de compra, aprobación, despacho, entrega y entrega estimada |
| `olist_order_items_dataset` | 112.650 | 7 | ítem de un pedido | Producto, vendedor, precio, flete y fecha límite de despacho |
| `olist_order_payments_dataset` | 103.886 | 5 | pago de un pedido | Medio de pago, cuotas y monto |
| `olist_order_reviews_dataset` | 99.224 | 7 | reseña | Puntuación 1–5, comentario y fechas de la encuesta (origen de la variable objetivo) |
| `olist_customers_dataset` | 99.441 | 5 | cliente por pedido | Ciudad, estado e identificador único del cliente |
| `olist_products_dataset` | 32.951 | 9 | producto | Categoría, dimensiones, peso, cantidad de fotos y largo de la descripción |
| `olist_sellers_dataset` | 3.095 | 4 | vendedor | Ciudad y estado del vendedor |

Dejamos afuera `olist_geolocation_dataset` (alrededor de un millón de coordenadas asociadas a códigos postales de 5 dígitos, cuya precisión no justificaba su costo de integración) y `product_category_name_translation` (le faltaban 2 categorías y presentaba errores de tipeo; se reemplazó por un diccionario propio de traducción al español).

### 2.2 Abstracción: ítem, atributos y estructuras

- Ítem de análisis (instancia): el pedido entregado con reseña, identificado por `order_id`. La información de varias filas de ítems y pagos se agregó al nivel del pedido.
- Estructura temporal: cada pedido tiene una secuencia de marcas de tiempo (compra → aprobación → despacho → entrega, y la fecha estimada de entrega). El período cubierto va del 15/09/2016 al 29/08/2018. Esta estructura se usó para construir variables de duración, para definir el momento de predicción y para particionar los datos en forma temporal.
- Estructura geográfica: cliente y vendedor tienen estado (27 y 22 valores) y, a partir de él, la región de Brasil (5 valores). Se usó para aproximar la distancia comprador–vendedor (`mismo_estado`, `misma_region`).
- Relaciones entre entidades: cliente–pedido–ítem–producto–vendedor. La relación pedido–vendedor permitió construir el historial del vendedor a lo largo del tiempo.

### 2.3 Clasificación de los atributos de la base consolidada

La base consolidada tiene 57 columnas, clasificadas en `src/variables.py` para usarse de forma idéntica en todos los notebooks:

| Grupo | Cantidad | Uso |
|---|---:|---|
| Referencia (identificadores, fechas originales, controles) | 15 | No se analizan ni se usan en el modelo |
| Variable objetivo (`insatisfecho`) | 1 | Lo que se predice |
| Información posterior al momento de predicción | 7 | Solo para el EDA (fuga de información) |
| Predictoras binarias | 4 | EDA y modelo |
| Predictoras categóricas | 8 | EDA y modelo |
| Predictoras numéricas | 22 | EDA y modelo |

Los atributos más relevantes para el análisis se describen a continuación (el diccionario completo se exporta en `data/procesado/diccionario_variables.csv`).

| Atributo | Descripción | Tipo | Unidad / valores |
|---|---|---|---|
| `insatisfecho` | 1 si `review_score` es 1–3; 0 si es 4–5 | Categórico binario (objetivo) | {0, 1} |
| `entrega_tardia` | 1 si el pedido llegó después del día estimado | Binario | {0, 1} |
| `despacho_tardio` | 1 si el vendedor despachó después de su fecha límite | Binario | {0, 1} |
| `mismo_estado` / `misma_region` | Cliente y vendedor principal en el mismo estado / región | Binario | {0, 1} |
| `dias_entrega_observados` | Días entre la compra y el momento de predicción | Cuantitativo continuo | días |
| `dias_anticipacion` | Días que el pedido llegó antes de la fecha estimada (0 si se atrasó) | Cuantitativo continuo | días |
| `dias_entrega_estimada` | Plazo de entrega prometido | Cuantitativo continuo | días |
| `dias_hasta_transportista` | Días entre la compra y el despacho al transportista | Cuantitativo continuo | días |
| `dias_despacho_vs_limite` | Despacho − fecha límite de despacho (> 0 = tarde) | Cuantitativo continuo | días |
| `horas_aprobacion` | Horas entre la compra y la aprobación del pago | Cuantitativo continuo | horas |
| `cant_items`, `cant_productos`, `cant_vendedores` | Ítems, productos distintos y vendedores distintos del pedido | Cuantitativo discreto | conteo |
| `precio_total`, `flete_total`, `valor_pagado` | Montos del pedido | Cuantitativo continuo | R$ |
| `ratio_flete_precio` | Flete total / precio total | Cuantitativo continuo | proporción |
| `peso_total_g`, `volumen_total_cm3` | Peso y volumen de los productos | Cuantitativo continuo | g, cm³ |
| `fotos_promedio`, `largo_descripcion_promedio` | Ficha del producto | Cuantitativo | fotos, caracteres |
| `cuotas`, `cant_medios_pago` | Cuotas máximas y medios de pago usados | Cuantitativo discreto | conteo |
| `vendedor_pedidos_previos` | Pedidos que el vendedor recibió antes de la compra | Cuantitativo discreto | conteo |
| `vendedor_tasa_retraso_previa` | Proporción de entregas tardías previas del vendedor | Cuantitativo continuo | [0, 1] |
| `vendedor_tasa_insatisf_previa` | Proporción de clientes insatisfechos previos del vendedor | Cuantitativo continuo | [0, 1] |
| `categoria_principal` | Categoría del ítem más caro del pedido | Categórico nominal | 74 categorías |
| `tipo_pago` | Medio de pago de mayor monto | Categórico nominal | 4 valores |
| `customer_region`, `seller_region` | Región de Brasil de cliente y vendedor | Categórico nominal | 5 regiones |
| `customer_state`, `seller_state` | Estado (sigla) de cliente y vendedor | Categórico nominal | 27 / 22 valores |
| `mes_compra` | Mes de la compra | Categórico ordinal (cíclico) | 1–12 |
| `dia_semana_compra` | Día de la semana de la compra | Categórico ordinal (cíclico) | 0 = lunes … 6 = domingo |
| `review_score` | Puntuación de la reseña | Categórico ordinal (solo EDA) | 1–5 |
| `dias_entrega_real`, `dias_retraso` | Duración real de la entrega y atraso respecto de lo estimado | Cuantitativo (solo EDA) | días |

---

## 3. Preparación y transformación de los datos

*Notebooks 01 (`01_carga_y_traduccion.ipynb`) y 02 (`02_preparacion_datos.ipynb`); funciones en `src/preparacion.py` y `src/diccionarios.py`.*

### 3.1 Carga y traducción

Las siete tablas se cargaron convirtiendo las fechas al tipo *datetime* y leyendo los códigos postales como texto para no perder los ceros iniciales. Se tradujeron al español la categoría del producto (diccionario propio de 73 categorías), el estado del pedido y el tipo de pago, y se agregó la región de Brasil de clientes y vendedores. Los controles posteriores no encontraron valores sin traducir; los únicos faltantes fueron 610 productos sin categoría en el origen. Los comentarios de las reseñas no se tradujeron porque se escriben junto con la puntuación y, por lo tanto, no pueden utilizarse como predictores.

### 3.2 Variable objetivo y reseñas duplicadas

Se creó `insatisfecho` a partir de `review_score`. En el aprendizaje supervisado cada instancia necesita una única etiqueta: de 99.224 reseñas para 98.673 pedidos, 547 pedidos tenían más de una reseña (429 coincidentes y 118 contradictorias, con una reseña satisfecha y otra insatisfecha). Nos quedamos con la reseña más reciente de cada pedido, por reflejar el estado final de la experiencia del cliente. El impacto es mínimo (118 pedidos sobre más de 95.000).

### 3.3 Selección de la población de estudio

Al cruzar el estado del pedido con la insatisfacción se observó que los pedidos no entregados tienen tasas de insatisfacción de entre 80 % y 96 % (por ejemplo, 84,8 % en cancelados y 95,9 % en procesamiento): en ellos el resultado es evidente y no requiere un modelo, y además las variables de entrega no existen. Trabajamos solo con los pedidos entregados, con fecha de entrega y con reseña (95.824 pedidos, el 97,1 % de los pedidos con reseña).

### 3.4 Momento de predicción y control de la fuga de información

Para que el modelo sirva en la práctica tiene que predecir antes de que el cliente conteste la encuesta. Olist genera la encuesta cuando ocurre lo primero entre la entrega del pedido y la fecha estimada de entrega. Por eso se definió:

> **momento de predicción = mínimo(fecha de entrega real, fecha estimada de entrega)**

La definición se verificó con los datos: en el 88,3 % de los pedidos la encuesta se crea al día siguiente del momento de predicción y en el 99,7 % ese mismo día o después. Se excluyeron 221 pedidos cuya reseña fue respondida antes del momento de predicción (casos atípicos). La base final quedó en 95.603 pedidos con 21,0 % de insatisfechos.

Todas las variables predictoras se recortaron a ese instante. Por ejemplo, si un pedido no llegó en la fecha estimada se sabe que está atrasado (`entrega_tardia = 1`), pero no cuántos días se atrasará; por eso `dias_entrega_real` y `dias_retraso` se conservaron solo para el EDA. Es lo que en clase vimos como fuga de información (*data leakage*): si el modelo usa datos que no tendría disponibles al momento de usarse, la evaluación da mejor de lo que realmente funcionaría.

### 3.5 Construcción de atributos

Variables temporales. Se calcularon los días de entrega observados, los días de anticipación respecto de la fecha prometida, el plazo prometido, las horas de aprobación del pago, los días hasta el despacho al transportista (observado hasta el momento de predicción), el mes y el día de la semana de la compra. `entrega_tardia` se comparó por día, porque la fecha estimada viene sin hora (00:00): un pedido entregado esa misma tarde no se considera atrasado. Además, se marcaron 1.363 pedidos (1,4 %) con fechas fuera de orden (compra → aprobación → despacho → entrega) para su tratamiento posterior.

Agregación de ítems y productos. Como la instancia del modelo es el pedido, la información de sus ítems se resumió con sumas (precio, flete, peso, volumen), conteos (ítems, productos y vendedores distintos) y promedios (fotos, largo de la descripción). Se derivó `ratio_flete_precio`. La categoría principal y el vendedor principal corresponden al ítem más caro del pedido.

Agregación de pagos. Se contó la cantidad de medios de pago, se tomó el máximo de cuotas y la suma pagada, y el tipo de pago principal es el de mayor monto.

Ubicación cliente–vendedor. `mismo_estado` y `misma_region` aproximan la distancia comprador–vendedor planteada en la propuesta. Se agregó `despacho_tardio` (el vendedor despachó después de su fecha límite), que separa la responsabilidad del vendedor de la del transportista.

Historial del vendedor sin fuga. Para cada pedido se calcularon `vendedor_pedidos_previos`, `vendedor_tasa_retraso_previa` y `vendedor_tasa_insatisf_previa` usando solo pedidos anteriores a la compra (y, en el caso de las tasas, solo entregas y reseñas ya ocurridas). Si las tasas se hubieran calculado con todos los pedidos del vendedor, incluirían la etiqueta del propio pedido y la de pedidos futuros. Cuando el vendedor aún no tenía historial, las tasas quedaron nulas.

### 3.6 Resultado

La base consolidada (`data/procesado/base_consolidada.csv`) tiene 95.603 filas y 57 columnas, con un pedido por fila (verificado). Las únicas variables con nulos son el historial del vendedor (5.864 y 5.228 casos), la ficha del producto (1.321), la aprobación del pago (14) y un pedido sin registro de pago.

---

## 4. Análisis exploratorio de datos (EDA)

*Notebook 03 (`03_eda.ipynb`). Pregunta que guía el análisis: ¿qué factores se asocian a que un cliente quede insatisfecho con un pedido entregado?* En esta etapa no se modifican los datos: los problemas se detectan y se documentan para el preprocesamiento.

### 4.1 Calidad de los datos

Valores faltantes. Los nulos no son aleatorios: tienen una causa conocida.

| Variable | Nulos | % de pedidos | Causa |
|---|---:|---:|---|
| `vendedor_tasa_insatisf_previa` | 5.864 | 6,13 | Vendedor sin reseñas previas (primeras ventas) |
| `vendedor_tasa_retraso_previa` | 5.228 | 5,47 | Vendedor sin entregas previas |
| `fotos_promedio`, `largo_descripcion_promedio` | 1.321 | 1,38 | Producto sin ficha en el origen |
| `horas_aprobacion` | 14 | 0,01 | Pedido sin fecha de aprobación |
| `cuotas`, `cant_medios_pago`, `tipo_pago`, `valor_pagado` | 1 | 0,00 | Pedido sin registro de pago |

En el caso del historial del vendedor el nulo tiene significado (vendedor nuevo), por lo que conviene conservar esa información en lugar de imputar sin más.

Duplicados. No hay filas ni `order_id` repetidos. Sin embargo, 2.633 clientes realizaron más de un pedido (5,8 % de los pedidos), lo que obliga a evitar que un mismo cliente quede a la vez en entrenamiento y prueba.

Valores imposibles o sospechosos.

| Chequeo | Pedidos | % insatisfechos |
|---|---:|---:|
| Fechas fuera de orden | 1.363 | 16,3 |
| Despacho anterior a la compra | 164 | 13,4 |
| Peso total = 0 g | 22 | 22,7 |
| Volumen total = 0 cm³ | 16 | 18,8 |
| Cuotas = 0 | 2 | 0,0 |
| Flete = 0 (probable envío gratis) | 335 | 13,1 |

La insatisfacción de estos grupos es similar o menor al promedio (21,0 %): no forman un grupo problemático, por lo que decidimos corregirlos (pasarlos a nulo e imputarlos) en lugar de eliminar pedidos.

Valores atípicos. Se cuantificaron con la regla del rango intercuartílico (moderados fuera de [Q1 − 1,5·IQR; Q3 + 1,5·IQR], extremos con 3·IQR), adecuada porque no supone normalidad. Montos, pesos y volúmenes presentan asimetrías de entre 6 y 12 y entre 8 % y 14 % de atípicos moderados, pero corresponden a ventas reales, no a errores.

### 4.2 Variable objetivo y desbalance

> *Figura 1. Distribución de `review_score` (izquierda, coloreada según la clase que genera) y de la variable objetivo `insatisfecho` (derecha).*

![Figura 1](figuras/03_01_variable_objetivo.png)

La puntuación es muy asimétrica: la nota 5 concentra el 59 % de las reseñas y la nota 1 es más frecuente que la 2 y la 3, lo que indica que los clientes insatisfechos tienden a los extremos. La variable objetivo está desbalanceada: 79,0 % de satisfechos frente a 21,0 % de insatisfechos (aprox. 3,8 a 1). Como se vio en las Clases 4 y 5, en este escenario la Exactitud (*Accuracy*) es engañosa: un clasificador que siempre predijera "satisfecho" acertaría el 79 % sin detectar a ningún insatisfecho. Por ello la evaluación se basará en métricas centradas en la clase positiva (minoritaria).

### 4.3 Análisis univariado de las variables numéricas

> *Figura 2. Histogramas de las 22 variables numéricas, recortados entre los percentiles 1 y 99 (línea discontinua: mediana; punteada: media).*

![Figura 2](figuras/03_02_numericas_distribucion.png)

| Variable | Media | Mediana | Asimetría | % atípicos moderados |
|---|---:|---:|---:|---:|
| `dias_entrega_observados` | 11,74 | 10,16 | 1,12 | 2,59 |
| `dias_anticipacion` | 11,98 | 11,98 | 1,04 | 2,12 |
| `dias_entrega_estimada` | 23,72 | 23,22 | 0,90 | 2,50 |
| `horas_aprobacion` | 10,27 | 0,34 | 4,43 | 9,27 |
| `dias_hasta_transportista` | 3,19 | 2,20 | 2,02 | 5,29 |
| `precio_total` | 136,85 | 86,25 | 9,76 | 7,93 |
| `flete_total` | 22,76 | 17,16 | 12,37 | 10,04 |
| `peso_total_g` | 2.382,08 | 750,00 | 6,60 | 14,01 |
| `vendedor_pedidos_previos` | 180,91 | 58,00 | 2,56 | 11,92 |
| `vendedor_tasa_insatisf_previa` | 0,20 | 0,19 | 1,84 | 3,74 |

Lo que más se destaca:

- Tiempos: la entrega observada tiene una mediana de 10 días frente a un plazo prometido de unos 23 días; la mayoría de los pedidos llega bastante antes de lo prometido. `dias_anticipacion` presenta un pico en 0 que corresponde a los pedidos atrasados.
- Aprobación del pago: casi instantánea (mediana 0,3 horas), con una cola larga por los medios que se acreditan con demora, como el boleto bancario.
- Montos y tamaño: distribuciones muy asimétricas, que motivan una transformación logarítmica.
- Conteos: ítems, productos, vendedores y medios de pago valen 1 en más del 90 % de los pedidos.
- Inválidos: `dias_hasta_transportista` (mínimo −171,21) y `dias_despacho_vs_limite` (mínimo −1.046,86) por errores de fecha; peso, volumen y cuotas con mínimo 0.

### 4.4 Análisis univariado de las variables binarias y categóricas

> *Figura 3. Distribución de las variables categóricas (% de pedidos).*

![Figura 3](figuras/03_03_categoricas_distribucion.png)

- Binarias: solo el 6,6 % de los pedidos llega atrasado y el 8,9 % tiene despacho tardío. El 36,0 % se compra a un vendedor del mismo estado y el 62,2 % a uno de la misma región.
- Medio de pago: la tarjeta de crédito domina (75,5 %).
- Ubicación: fuerte concentración en el Sudeste (68,6 % de los clientes y 83,5 % de los vendedores); São Paulo concentra el 42,1 % de los clientes y el 70,9 % de los vendedores. Varios estados tienen muy pocos pedidos, por lo que la región resume mejor la ubicación.
- Categoría del producto: alta cardinalidad (74 categorías); la más frecuente (cama, mesa y baño) concentra solo el 9,5 % y las 5 más frecuentes el 39,3 %. Conviene agrupar las poco frecuentes.
- Mes de compra: la menor frecuencia de septiembre a diciembre no es estacional: esos meses tienen datos de un solo año dentro del período cubierto.

### 4.5 Relación de cada variable con la insatisfacción (análisis bivariado)

Para cada variable se comparó el porcentaje de insatisfechos entre grupos o quintiles, tomando como referencia el promedio general (21 %).

> *Figura 4. Porcentaje de insatisfechos según las variables binarias (línea: promedio).*

![Figura 4](figuras/03_05_binarias_vs_insatisfaccion.png)

| Variable | Valor | Pedidos | % insatisfechos |
|---|---|---:|---:|
| `entrega_tardia` | no / sí | 89.263 / 6.340 | 17,3 / 73,5 |
| `despacho_tardio` | no / sí | 87.073 / 8.530 | 19,8 / 34,0 |
| `mismo_estado` | no / sí | 61.174 / 34.429 | 22,7 / 18,1 |
| `misma_region` | no / sí | 36.122 / 59.481 | 22,4 / 20,2 |
| `cant_vendedores` | 1 / más de 1 | 94.347 / 1.256 | 20,5 / 60,7 |
| `cant_productos` | 1 / más de 1 | 92.455 / 3.148 | 20,2 / 44,8 |
| `cant_items` | 1 / más de 1 | 86.100 / 9.503 | 19,4 / 36,2 |
| `cant_medios_pago` | 1 / más de 1 | 92.756 / 2.847 | 21,0 / 22,5 |

> *Figura 5. Porcentaje de insatisfechos según medio de pago, región del cliente y del vendedor, mes y día de la semana de la compra.*

![Figura 5](figuras/03_06_categoricas_vs_insatisfaccion.png)

> *Figura 6. Categorías con menor y mayor porcentaje de insatisfechos (26 categorías con al menos 500 pedidos).*

![Figura 6](figuras/03_07_categoria_vs_insatisfaccion.png)

> *Figura 7. Porcentaje de insatisfechos por quintil de cada variable numérica continua (T1 = 20 % de valores más bajos … T5 = 20 % más altos).*

![Figura 7](figuras/03_08_numericas_vs_insatisfaccion.png)

Para comparar todas las variables con una misma vara se usó la AUC univariada para las numéricas (capacidad discriminante de la variable por sí sola; 0,5 = sin relación) y la V de Cramér corregida por sesgo, basada en el estadístico chi-cuadrado, para las binarias y categóricas.

> *Figura 8. Relación de cada variable con la insatisfacción: AUC univariada (numéricas) y V de Cramér (binarias y categóricas).*

![Figura 8](figuras/03_10_ranking_variables.png)

| Numéricas (AUC univariada) | AUC | Binarias y categóricas (V de Cramér) | V |
|---|---:|---|---:|
| `dias_entrega_observados` | 0,643 | `entrega_tardia` | 0,343 |
| `dias_anticipacion` | 0,623 | `despacho_tardio` | 0,099 |
| `dias_hasta_transportista` | 0,571 | `mes_compra` | 0,097 |
| `flete_total` | 0,563 | `categoria_principal` | 0,080 |
| `vendedor_tasa_insatisf_previa` | 0,557 | `customer_state` | 0,077 |
| `dias_despacho_vs_limite` | 0,547 | `mismo_estado` | 0,053 |
| `cant_items` | 0,546 | `customer_region` | 0,041 |
| … | … | … | … |
| `horas_aprobacion` | 0,507 | `dia_semana_compra` | 0,017 |
| `cant_medios_pago` | 0,501 | `tipo_pago` | 0,008 |

> *Figura 9. Diagramas de caja de las 8 variables numéricas (sin conteos) más relacionadas con la insatisfacción, según la clase del pedido.*

![Figura 9](figuras/03_11_boxplot_por_clase.png)

De este análisis sacamos lo siguiente:

- El atraso domina: `entrega_tardia` tiene una V de Cramér de 0,343, más de tres veces la siguiente. Los pedidos del quintil con más días de entrega y los que llegan sin anticipación respecto de lo prometido duplican el promedio (aprox. 39 % de insatisfechos).
- Pedidos complejos: con más de un vendedor la insatisfacción llega al 60,7 %, con más de un producto al 44,8 % y con más de un ítem al 36,2 %; son pocos pedidos, pero muy afectados.
- Demoras del vendedor y su historial: el despacho tardío eleva la insatisfacción (34,0 % frente a 19,8 %) y la insatisfacción previa del vendedor la aumenta de forma escalonada (de 17 % en el primer quintil a 27 % en el quinto).
- Categoría: entre las categorías con al menos 500 pedidos, la insatisfacción varía entre aprox. 15 % (valijas) y aprox. 36 % (muebles de oficina).
- Poca o ninguna relación: medio de pago, día de la semana, horas de aprobación, fotos, largo de la descripción y cantidad de medios de pago.
- Salvo el atraso, cada variable aporta poco por sí sola (AUC máxima 0,64): el modelo deberá combinar varias, lo que justifica probar modelos capaces de captar interacciones (árboles y *ensembles*) además de la Regresión Logística.

### 4.6 Correlaciones, redundancia y control de la fuga de información

Usamos la correlación de Spearman en lugar de la de Pearson porque muchas variables son muy asimétricas y tienen atípicos: Spearman compara el orden de los valores, es más robusta y capta relaciones monótonas no lineales.

> *Figura 10. Matriz de correlación de Spearman entre variables numéricas, binarias y el objetivo.*

![Figura 10](figuras/03_09_correlaciones.png)

- Con el objetivo: ninguna predictora tiene una correlación alta; las mayores son `entrega_tardia` (0,343), `dias_entrega_observados` (0,203) y `dias_anticipacion` (−0,174).
- Redundancia entre predictoras (|r| ≥ 0,7): `precio_total`–`valor_pagado` (0,990), `precio_total`–`ratio_flete_precio` (−0,785), `peso_total_g`–`volumen_total_cm3` (0,781) y `ratio_flete_precio`–`valor_pagado` (−0,706). Variables tan correlacionadas aportan casi la misma información y afectan especialmente a la Regresión Logística (multicolinealidad).
- Ubicación: `mismo_estado` se correlaciona negativamente con los días de entrega (−0,51) y con el flete (−0,56): un vendedor cercano implica un envío más rápido y barato.
- Control de fuga: ninguna predictora tiene una relación sospechosamente alta con el objetivo, a diferencia de `review_score` (−0,798), que define la etiqueta. Notar que `dias_entrega_real` (0,221) y `dias_retraso` (0,177) tienen correlaciones moderadas y aun así se excluyen: la fuga no se define por la magnitud de la correlación, sino por cuándo se conoce la variable respecto del momento de predicción.

### 4.7 Análisis multivariado: ¿los efectos se mantienen al controlar por el atraso?

Dado que el atraso es tan fuerte, otras variables podrían estar asociadas a la insatisfacción solo a través de él (variables de confusión). Para separar efectos directos de indirectos se estratificó por `entrega_tardia`.

> *Figura 11. Porcentaje de insatisfechos por mes de compra (todos, a tiempo y atrasados) y porcentaje de pedidos atrasados por mes.*

![Figura 11](figuras/03_12_mes_atraso.png)

> *Figura 12. Porcentaje de insatisfechos según región del cliente y atraso, y porcentaje de pedidos atrasados por región.*

![Figura 12](figuras/03_13_region_atraso.png)

> *Figura 13. Evolución mensual de la insatisfacción y de los atrasos (meses con al menos 500 pedidos).*

![Figura 13](figuras/03_14_evolucion_mensual.png)

| Condición | Entrega | % insat. si NO | % insat. si SÍ | Pedidos con SÍ |
|---|---|---:|---:|---:|
| Más de 1 vendedor | a tiempo | 16,7 | 60,5 | 1.244 |
| | atrasado | 73,5 | 83,3 | 12 |
| Más de 1 producto distinto | a tiempo | 16,4 | 43,6 | 3.033 |
| | atrasado | 73,4 | 77,4 | 115 |
| Más de 1 ítem | a tiempo | 15,4 | 34,1 | 9.014 |
| | atrasado | 73,4 | 75,1 | 489 |
| Despacho tardío del vendedor | a tiempo | 16,8 | 23,9 | 6.807 |
| | atrasado | 73,3 | 74,0 | 1.723 |
| Vendedor del mismo estado | a tiempo | 18,1 | 16,0 | 32.896 |
| | atrasado | 76,8 | 63,1 | 1.533 |

Al separar por atraso vemos que:

- Mes de compra: febrero (27,2 %), marzo (27,6 %) y noviembre (25,9 %) son los meses con más insatisfacción y también con más atrasos (11,6 %, 14,8 % y 12,3 %, frente a 1,8–7,3 % en el resto). Entre los pedidos entregados a tiempo la insatisfacción mensual solo varía entre 14,4 % y 19,8 %: casi todo el "efecto mes" es efecto del atraso.
- Evolución temporal: no se trata de estacionalidad sino de dos episodios puntuales, noviembre de 2017 (25,9 % de insatisfechos, 12,3 % de atrasos) y febrero–marzo de 2018 (28,8 % y 30,3 %; 14,0 % y 18,7 % de atrasos). La tasa mensual varía entre 16,2 % y 30,3 %, lo que aconseja validar el modelo respetando el orden temporal.
- Región: el Nordeste tiene 12,4 % de pedidos atrasados frente a 5,8–8,2 % en las demás regiones; entre los pedidos a tiempo las diferencias se reducen a 16,8 % (Sur) – 20,0 % (Norte). La región pesa sobre todo por la logística.
- Pedidos complejos: su efecto no se explica por el atraso. Entre los pedidos a tiempo, la insatisfacción con más de un vendedor es 60,5 % (frente a 16,7 %), y además estos pedidos casi no se atrasan (1,0 % frente a 6,7 %). Es un factor propio, aunque basado en pocos casos.
- Despacho tardío: su efecto se reduce mucho entre los pedidos a tiempo y desaparece entre los atrasados: es mayormente indirecto, a través del atraso.

### 4.8 Síntesis del EDA

1. Entrega atrasada: 73,5 % frente a 17,3 % (factor dominante).
2. Pedidos con varios vendedores, productos o ítems: efecto independiente del atraso.
3. Demoras del vendedor (despacho tardío, días hasta el transportista), en parte indirectas.
4. Historial del vendedor: la insatisfacción crece con la insatisfacción previa de sus clientes.
5. Contexto (región, mes, distancia): en buena parte explicado por la logística.

Hay que aclarar que son asociaciones y no relaciones causales. Con esto definimos las decisiones del preprocesamiento que se describen en la sección siguiente.

---

## 5. Preprocesamiento para el modelado

*Notebook 04 (`04_preprocesamiento.ipynb`).*

### 5.1 Vendedores sin historial

Antes de imputar se creó la variable indicadora `vendedor_sin_historial` (6,1 % de los pedidos). Sin ella, tras imputar con la mediana un vendedor nuevo sería indistinguible de uno "promedio"; la indicadora preserva el significado del faltante.

### 5.2 Corrección de valores inválidos

Los valores imposibles se trataron como ruido y se pasaron a nulo para imputarlos después, conservando el resto del pedido: despachos anteriores a la compra o posteriores a la entrega (185 pedidos), fechas límite de despacho más de un año posteriores al despacho, horas de aprobación negativas, pesos y cuotas iguales a 0. No se eliminó ningún pedido.

### 5.3 Selección de características

Siguiendo los criterios de selección de características de la Clase 5, aplicados aquí por conocimiento del dominio y resultados del EDA, se excluyeron:

- identificadores y fechas originales;
- toda la información posterior al momento de predicción (fuga);
- `valor_pagado` (correlación 0,99 con `precio_total`) y `volumen_total_cm3` (0,78 con `peso_total_g`), por redundancia;
- los estados de cliente y vendedor (se usa la región, con 5 categorías estables frente a 27 con varias casi vacías);
- `mes_compra`, porque su efecto correspondía a episodios de atraso que no se repiten entre años: el modelo podría memorizar el calendario de la muestra sin generalizar al futuro.

Quedaron 30 variables predictoras: 5 numéricas con transformación logarítmica, 15 numéricas restantes, 5 binarias, 4 categóricas y la categoría principal del producto.

### 5.4 Partición entrenamiento / prueba

La partición respeta el orden temporal, porque el modelo se usaría para predecir pedidos futuros, el historial del vendedor depende del tiempo y el EDA mostró que la insatisfacción cambia entre meses:

- Prueba: pedidos comprados desde el 1/6/2018 (junio a agosto de 2018): 18.511 pedidos, 16,6 % de insatisfechos.
- Entrenamiento: pedidos anteriores, excluyendo a los clientes que también aparecen en la prueba (487 pedidos) para que ningún cliente quede de ambos lados: 76.605 pedidos, 22,1 % de insatisfechos.

### 5.5 Transformaciones

Todos los parámetros de las transformaciones se aprenden únicamente con el entrenamiento (`fit_transform`) y se aplican sin reajustar a la prueba (`transform`), como se indicó en la Clase 7 para la normalización, a fin de evitar una fuga sutil desde la prueba.

| Paso | Técnica | Justificación |
|---|---|---|
| Imputación | Mediana (numéricas), valor más frecuente (binarias), categoría `sin_dato` (categóricas) | La mediana es robusta frente a distribuciones asimétricas |
| Transformación | `log1p` sobre precio, flete, ratio flete/precio, peso y pedidos previos del vendedor | Reduce la asimetría (6–12) conservando los atípicos, que son ventas reales; admite ceros |
| Escalado | Estandarización (`StandardScaler`): media 0 y desvío 1 | Necesario para que la Regresión Logística regularizada trate a todas las variables en la misma escala |
| Codificación | *One-hot* para tipo de pago, regiones y día de la semana; para `categoria_principal` se conservan las 15 más frecuentes y el resto se agrupa | Reduce la alta cardinalidad (74 categorías) |

El resultado son 63 columnas predictoras, sin nulos, guardadas junto con la variable objetivo y la partición en `data/procesado/base_preprocesada.csv` (95.116 filas).

### 5.6 Tratamiento del desbalance de clases

Entre las técnicas vistas en la Clase 5 (submuestreo, sobremuestreo y ponderación de clases) elegimos la ponderación de clases (`class_weight='balanced'` en scikit-learn y `scale_pos_weight` = 3,40 en XGBoost), que penaliza más los errores sobre la clase minoritaria sin eliminar ni crear datos. No usamos SMOTE porque la mayoría de las variables son binarias o codificadas *one-hot*: la interpolación entre vecinos generaría pedidos imposibles (valores intermedios entre 0 y 1). Además, el desbalance es moderado (aprox. 3,5 a 1 en entrenamiento).

---

## 6. Modelado y evaluación

*Notebook 05 (`05_modelado.ipynb`).*

### 6.1 Técnicas utilizadas

| Técnica | Fundamento (clase) | Rol en el trabajo |
|---|---|---|
| Regresión Logística | Modelo lineal de caja blanca; `C` es la inversa de la regularización (Clase 7) | Línea de base interpretable |
| Árbol de Decisión (CART) | Partición recursiva del espacio con índice de Gini o entropía; profundidad y tamaño mínimo de hoja controlan el sobreajuste (Clase 3) | Modelo no lineal interpretable |
| Random Forest | *Ensemble* por *bagging*: muchos árboles entrenados con distintas muestras y subconjuntos de atributos, combinados por votación (Clase 4) | Captar interacciones reduciendo la varianza |
| XGBoost | *Ensemble* por *boosting*: árboles secuenciales que corrigen los errores de los anteriores (Clase 4) | Maximizar el rendimiento predictivo |

### 6.2 Métricas de evaluación

Con clases desbalanceadas se descartó la Exactitud y se utilizaron las métricas de la Clase 4:

| Métrica | Qué mide |
|---|---|
| Exhaustividad (*Recall*) | Proporción de insatisfechos reales que el modelo detecta. Métrica prioritaria: no detectar a un insatisfecho cuesta más que contactar de más a un satisfecho |
| Precisión (*Precision*) | Proporción de pedidos marcados como insatisfechos que efectivamente lo son |
| F-score (F1) | Media armónica entre Precisión y Exhaustividad |
| PR-AUC | Área bajo la curva Precision-Recall; no depende del umbral y se concentra en la clase positiva. El azar obtiene la proporción de positivos |
| ROC-AUC | Área bajo la curva ROC; 0,5 = azar |

Como referencia se usó un clasificador aleatorio estratificado (`DummyClassifier`), que en validación obtuvo PR-AUC 0,198 y ROC-AUC 0,501.

### 6.3 Diseño experimental

Conjuntos. El entrenamiento (hasta mayo de 2018) se usa para comparar configuraciones; su 20 % más reciente (validación, 15.321 pedidos, 19,7 % de insatisfechos) se usa para elegir el umbral; la prueba (18.511 pedidos) se usa una sola vez para la evaluación final. De esta forma la estimación final no está sesgada por las decisiones tomadas.

Validación cruzada temporal. Usamos `TimeSeriesSplit` con 4 particiones: el entrenamiento se divide en 5 bloques consecutivos y en cada vuelta se entrena con los bloques anteriores y se valida con el siguiente. Es la variante de la validación cruzada que respeta el orden temporal y permite estimar el rendimiento con menor varianza que una sola partición. La proporción de insatisfechos de los bloques de validación fue de 18,1 %, 24,1 %, 28,9 % y 19,7 %, lo que anticipa una variabilidad alta entre vueltas.

Configuraciones. Probamos 21 configuraciones (5 o 6 por técnica), cumpliendo el requisito de al menos 5 ejecuciones con distintos hiperparámetros por técnica:

| Técnica | Hiperparámetros variados |
|---|---|
| Regresión Logística (5) | `C` ∈ {0,01; 0,1; 1; 10}, con y sin `class_weight='balanced'` |
| Árbol de Decisión (6) | criterio (gini / entropía), `max_depth` ∈ {4, 6, 8, 12, sin límite}, `min_samples_leaf` ∈ {50, 100} |
| Random Forest (5) | `n_estimators` ∈ {100, 200, 300}, `max_depth` ∈ {8, 12, 16, sin límite}, `min_samples_leaf` ∈ {5, 20}, `balanced` / `balanced_subsample` |
| XGBoost (5) | `n_estimators` ∈ {100, 300, 500}, `max_depth` ∈ {3, 4, 6}, `learning_rate` ∈ {0,03; 0,05; 0,1}, submuestreo 0,8, con y sin `scale_pos_weight` |

### 6.4 Resultados de la validación cruzada temporal

Media de las 4 vueltas (umbral 0,5). PR-AUC de referencia del azar: 0,227.

| Técnica | Configuración | Recall | Precision | F1 | PR-AUC | ROC-AUC | Desvío PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Regresión Logística | C=1, sin balanceo | 0,292 | 0,721 | 0,408 | 0,497 | 0,713 | 0,119 |
| Regresión Logística | C=1, balanceada | 0,563 | 0,402 | 0,467 | 0,497 | 0,714 | 0,119 |
| Regresión Logística | C=0,1, balanceada | 0,566 | 0,400 | 0,466 | 0,496 | 0,714 | 0,119 |
| Regresión Logística | C=0,01, balanceada | 0,579 | 0,389 | 0,462 | 0,494 | 0,714 | 0,120 |
| Regresión Logística | C=10, balanceada | 0,563 | 0,403 | 0,467 | 0,496 | 0,714 | 0,119 |
| Árbol de Decisión | gini, prof. 4 | 0,602 | 0,378 | 0,454 | 0,464 | 0,704 | 0,123 |
| Árbol de Decisión | gini, prof. 6 | 0,589 | 0,380 | 0,459 | 0,468 | 0,697 | 0,126 |
| Árbol de Decisión | gini, prof. 8, hoja 50 | 0,573 | 0,377 | 0,453 | 0,475 | 0,699 | 0,122 |
| Árbol de Decisión | entropía, prof. 6 | 0,585 | 0,382 | 0,459 | 0,465 | 0,698 | 0,129 |
| Árbol de Decisión | gini, prof. 12, hoja 100 | 0,604 | 0,351 | 0,442 | 0,474 | 0,689 | 0,128 |
| Árbol de Decisión | gini, sin límite | 0,339 | 0,337 | 0,338 | 0,267 | 0,573 | 0,071 |
| Random Forest | 100 árboles, prof. 8 | 0,537 | 0,425 | 0,473 | 0,497 | 0,715 | 0,122 |
| Random Forest | 200 árboles, prof. 12 | 0,491 | 0,452 | 0,470 | 0,492 | 0,713 | 0,121 |
| Random Forest | 200 árboles, prof. 16, hoja 20 | 0,544 | 0,420 | 0,473 | 0,499 | 0,717 | 0,119 |
| Random Forest | 300 árboles, prof. 12, balanced_subsample | 0,403 | 0,525 | 0,451 | 0,485 | 0,707 | 0,126 |
| Random Forest | 200 árboles, sin límite, hoja 5 | 0,449 | 0,494 | 0,470 | 0,494 | 0,712 | 0,120 |
| XGBoost | 100 árboles, prof. 3, lr 0,1 | 0,517 | 0,435 | 0,472 | 0,501 | 0,716 | 0,119 |
| XGBoost | 300 árboles, prof. 4, lr 0,05 | 0,499 | 0,438 | 0,466 | 0,494 | 0,709 | 0,126 |
| XGBoost | 300 árboles, prof. 6, lr 0,05 | 0,462 | 0,451 | 0,454 | 0,481 | 0,697 | 0,129 |
| XGBoost | 500 árboles, prof. 4, lr 0,03, submuestreo 0,8 | 0,496 | 0,444 | 0,467 | 0,498 | 0,712 | 0,125 |
| XGBoost | 300 árboles, prof. 4, lr 0,05, sin balanceo | 0,288 | 0,713 | 0,402 | 0,496 | 0,712 | 0,124 |

> *Figura 14. PR-AUC media (± desvío) de las 21 configuraciones en la validación cruzada temporal; la línea punteada indica el azar.*

![Figura 14](figuras/05_01_configuraciones_validacion.png)

Lo que observamos en esta tabla:

- Todas las configuraciones, salvo el árbol sin límite de profundidad, superan claramente al azar (PR-AUC aprox. 0,46–0,50 frente a 0,227).
- Las diferencias entre técnicas son menores que el desvío entre vueltas (aprox. 0,12): Regresión Logística, Random Forest y XGBoost rinden prácticamente igual. El desvío alto se debe a que la proporción de insatisfechos y de atrasos cambia mucho entre períodos.
- El balanceo modifica el umbral, no el ordenamiento: sin ponderación de clases el *Recall* con umbral 0,5 cae a aprox. 0,29, pero la PR-AUC se mantiene, porque el modelo ordena los pedidos por riesgo de la misma manera.
- En la Regresión Logística, variar `C` en tres órdenes de magnitud casi no modifica los resultados: la regularización no es determinante con este volumen de datos.
- El árbol sin límite de profundidad sobreajusta (PR-AUC 0,267): memoriza el entrenamiento y no generaliza. Limitar la profundidad entre 4 y 12 lo mejora sustancialmente, en línea con lo visto en la Clase 3 sobre el control del crecimiento del árbol.

### 6.5 Selección de modelos y ajuste del umbral

Para cada técnica nos quedamos con la configuración con mayor PR-AUC media, por no depender del umbral y resumir el equilibrio entre Precisión y Exhaustividad de la clase positiva:

| Técnica | Configuración elegida | PR-AUC media | ROC-AUC media |
|---|---|---:|---:|
| XGBoost | 100 árboles, prof. 3, lr 0,1 | 0,501 | 0,716 |
| Random Forest | 200 árboles, prof. 16, hoja 20 | 0,499 | 0,717 |
| Regresión Logística | C=1, sin balanceo | 0,497 | 0,713 |
| Árbol de Decisión | gini, prof. 8, hoja 50 | 0,475 | 0,699 |

En la Regresión Logística quedó elegida la versión sin balanceo. No lo vimos como un problema: su PR-AUC es la misma que la de la versión balanceada, y el desbalance lo compensamos después con el umbral.

Umbral de decisión. Por defecto un pedido se clasifica como insatisfecho si su probabilidad es ≥ 0,5. Como en este problema es más costoso no detectar a un insatisfecho que generar una falsa alarma, se eligió el umbral que maximiza el F2, variante del F-score que pondera el *Recall* el doble que la *Precision*. El umbral se calculó entrenando cada modelo con el 80 % más antiguo del entrenamiento y evaluando sobre la validación, sin usar la prueba:

| Técnica | Umbral elegido |
|---|---:|
| XGBoost | 0,327 |
| Random Forest | 0,332 |
| Regresión Logística | 0,135 |
| Árbol de Decisión | 0,316 |

### 6.6 Evaluación final en el conjunto de prueba

Cada modelo se reentrenó con todo el entrenamiento y se evaluó una sola vez en la prueba (junio–agosto de 2018). Referencia del azar en prueba: PR-AUC 0,166; ROC-AUC 0,500.

| Técnica | Umbral | Recall | Precision | F1 | PR-AUC | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| XGBoost | 0,5 | 0,333 | 0,394 | 0,361 | 0,357 | 0,673 |
| XGBoost | 0,327 | 0,774 | 0,208 | 0,328 | 0,357 | 0,673 |
| Random Forest | 0,5 | 0,328 | 0,385 | 0,354 | 0,353 | 0,670 |
| Random Forest | 0,332 | 0,833 | 0,194 | 0,314 | 0,353 | 0,670 |
| Regresión Logística | 0,5 | 0,175 | 0,568 | 0,268 | 0,350 | 0,668 |
| Regresión Logística | 0,135 | 0,738 | 0,215 | 0,332 | 0,350 | 0,668 |
| Árbol de Decisión | 0,5 | 0,350 | 0,344 | 0,347 | 0,330 | 0,656 |
| Árbol de Decisión | 0,316 | 0,802 | 0,192 | 0,310 | 0,330 | 0,656 |

> *Figura 15. Métricas de los cuatro modelos en el conjunto de prueba con el umbral ajustado.*

![Figura 15](figuras/05_02_metricas_prueba.png)

> *Figura 16. Curvas Precision-Recall de los cuatro modelos en el conjunto de prueba (línea punteada: azar, 0,17).*

![Figura 16](figuras/05_03_curvas_pr.png)

> *Figura 17. Matrices de confusión en el conjunto de prueba con el umbral ajustado.*

![Figura 17](figuras/05_04_matrices_confusion.png)

Matrices de confusión con umbral ajustado (prueba: 15.443 satisfechos y 3.068 insatisfechos):

| Técnica | VN | FP | FN | VP |
|---|---:|---:|---:|---:|
| XGBoost | 6.380 | 9.063 | 692 | 2.376 |
| Random Forest | 4.790 | 10.653 | 512 | 2.556 |
| Regresión Logística | 7.158 | 8.285 | 805 | 2.263 |
| Árbol de Decisión | 5.112 | 10.331 | 606 | 2.462 |

Lectura operativa: priorización por riesgo. Si la plataforma ordena los pedidos por probabilidad estimada y contacta solo a una fracción de mayor riesgo, el porcentaje del total de insatisfechos alcanzado es:

| Técnica | Contactando al 10 % | al 20 % | al 30 % | al 50 % |
|---|---:|---:|---:|---:|
| XGBoost | 27,8 % | 40,6 % | 50,9 % | 69,1 % |
| Random Forest | 27,0 % | 39,5 % | 50,8 % | 68,2 % |
| Regresión Logística | 26,7 % | 40,3 % | 50,3 % | 68,1 % |
| Árbol de Decisión | 26,7 % | 38,2 % | 49,3 % | 67,4 % |

Eligiendo al azar, contactar al 20 % alcanzaría al 20 % de los insatisfechos: los modelos duplican esa cobertura.

### 6.7 Descenso del rendimiento entre validación y prueba

La PR-AUC baja de alrededor de 0,50 en la validación cruzada a 0,35 en la prueba. Al principio pensamos en sobreajuste, pero no cierra: la caída es igual en las cuatro técnicas, incluida la Regresión Logística, que casi no puede sobreajustar. Mirando la proporción de entregas tardías en cada período aparece la explicación:

| Conjunto | % entregas tardías | % insatisfechos |
|---|---:|---:|
| Ajuste (80 % más antiguo del entrenamiento) | 7,7 | 22,8 |
| Validación (20 % más reciente) | 6,1 | 19,7 |
| Prueba (jun–ago 2018) | 3,5 | 16,6 |

En el período de prueba hubo menos de la mitad de entregas tardías que en el ajuste. Como el atraso es el factor más asociado a la insatisfacción, en la prueba hay menos casos "fáciles" de detectar y el resto de la insatisfacción depende de factores no observados (calidad del producto, correspondencia con la descripción, expectativas del cliente). Es decir, los datos cambiaron con el tiempo. Con una partición aleatoria esto no lo hubiéramos visto, y las métricas habrían salido más altas de lo que el modelo lograría en la práctica.

### 6.8 Importancia de las variables

> *Figura 18. Las 15 variables más importantes del modelo XGBoost.*

![Figura 18](figuras/05_05_importancia_xgboost.png)

| Variable (XGBoost) | Importancia |
|---|---:|
| `entrega_tardia` | 0,467 |
| `cant_items` | 0,100 |
| `dias_anticipacion` | 0,094 |
| `dias_entrega_observados` | 0,037 |
| `cant_vendedores` | 0,032 |
| `cant_productos` | 0,031 |
| `vendedor_tasa_insatisf_previa` | 0,022 |
| `dias_hasta_transportista` | 0,012 |

En la Regresión Logística, `entrega_tardia` también tiene, por lejos, el coeficiente positivo más alto (2,133), seguida por `dias_entrega_observados` (0,236), `cant_items` (0,176), `cant_vendedores` (0,173), `vendedor_tasa_insatisf_previa` (0,111) y `despacho_tardio` (0,099). Los coeficientes de las variables *one-hot* (región, tipo de pago, categoría) deben leerse en relación con las demás categorías de la misma variable y no como efectos aislados. Ambos modelos coinciden con el EDA: atraso, complejidad del pedido, tiempos de entrega e historial del vendedor.

---

## 7. Comparación de técnicas y discusión

En la prueba, XGBoost obtuvo la PR-AUC y la ROC-AUC más altas (0,357 y 0,673), muy cerca de Random Forest (0,353 y 0,670) y de la Regresión Logística (0,350 y 0,668). El Árbol de Decisión quedó un poco abajo (0,330 y 0,656). Pero entre las tres primeras la diferencia es de unas 7 milésimas de PR-AUC, cuando en la validación cruzada el desvío entre vueltas fue de 0,12. Con esos números no podemos decir que una técnica sea mejor que otra.

Si rinden igual, nos inclinamos por la Regresión Logística, porque es más simple de mantener y se puede explicar a partir de sus coeficientes. XGBoost tendría sentido si lo único que importa es exprimir el rendimiento. Lo que sí se ve claro es que los dos ensembles (Random Forest por bagging y XGBoost por boosting) superan al árbol solo, como se vio en la Clase 4.

El umbral pesa mucho en el resultado. Con 0,5 los modelos detectan apenas un tercio de los insatisfechos; con el umbral elegido por F2 detectan entre 3 y 4 de cada 5, pero la precisión queda en 0,20. Para una acción barata, como un mensaje automático, nos parece aceptable. Si la acción fuera cara convendría subir el umbral: contactando solo al 10 % de mayor riesgo ya se llega al 27-28 % de los insatisfechos.

Respecto de la propuesta original, cambiamos algunas cosas. Habíamos planteado comparar SMOTE, ADASYN y submuestreo, usar GridSearchCV con validación cruzada estratificada y probar LightGBM. Terminamos usando pesos de clase (por la cantidad de variables binarias y one-hot), 21 configuraciones elegidas a mano con validación cruzada temporal, que es más adecuada para datos ordenados en el tiempo, y XGBoost como único modelo de boosting.

---

## 8. Conclusiones

1. Con la información disponible antes de la encuesta se puede anticipar en parte la insatisfacción. Los modelos duplican al azar en PR-AUC (0,35 contra 0,166) y, contactando al 20 % de pedidos de mayor riesgo, llegan a alrededor del 40 % de los insatisfechos.
2. El atraso en la entrega es lo que más pesa, tanto en el EDA como en los modelos, y explica también gran parte de las diferencias por región y por mes.
3. Los pedidos con varios vendedores, productos o ítems tienen mucha más insatisfacción incluso cuando llegan a tiempo, así que es un factor aparte del atraso.
4. Regresión Logística, Random Forest y XGBoost rindieron prácticamente igual. El árbol sin límite de profundidad sobreajustó, como era de esperar.
5. Ajustar el umbral cambia mucho el uso del modelo: se pasa de detectar un tercio a tres cuartos de los insatisfechos, y la elección entre precisión y recall pasa a ser una decisión del negocio.
6. Lo más importante fue cómo tratamos el tiempo. Definir el momento de predicción evitó la fuga de información, y la partición temporal mostró un cambio en los datos que con una partición aleatoria no habríamos visto.

---

## 9. Limitaciones y trabajo futuro

Limitaciones de los datos

- La insatisfacción depende de factores no registrados (calidad real del producto, correspondencia con la descripción, expectativas del cliente), lo que fija un techo al rendimiento alcanzable.
- La definición de insatisfacción (puntuaciones 1–3) es una decisión de negocio; otra definición (por ejemplo, solo 1–2) cambiaría la proporción de clases y las métricas.
- El período cubierto es acotado (septiembre de 2016 a agosto de 2018, con pocos pedidos en 2016) y los episodios de alta insatisfacción no se repiten entre años.
- La distancia comprador–vendedor se aproximó con estado y región, sin calcular la distancia geográfica exacta.
- Algunos efectos se basan en pocos casos (1.256 pedidos con más de un vendedor, solo 12 de ellos atrasados).

Limitaciones del análisis

- El rendimiento cae en el período de prueba por el cambio en la proporción de entregas tardías; el modelo debería reentrenarse periódicamente.
- El umbral se eligió con un modelo entrenado sobre el 80 % del entrenamiento y se aplicó al modelo reentrenado con el 100 %; las probabilidades de ambos son similares, pero no idénticas.
- No se evaluaron empíricamente las técnicas de remuestreo previstas en la propuesta (SMOTE, ADASYN, submuestreo aleatorio), ni LightGBM, ni una búsqueda exhaustiva con GridSearchCV.
- No se aplicaron métodos formales de selección de características (filtrado, *wrapper* o integrados, Clase 5); la selección se basó en criterios de dominio, redundancia y fuga. Las variables con poca relación individual se conservaron.

Trabajo futuro

- Comparar empíricamente la ponderación de clases con Random Under Sampling, SMOTE-NC (variante para variables categóricas) y ADASYN, aplicados solo sobre el entrenamiento.
- Ampliar la búsqueda de hiperparámetros (por ejemplo, GridSearchCV o búsqueda aleatoria sobre `TimeSeriesSplit`) e incorporar LightGBM.
- Incorporar información de texto de reseñas anteriores del mismo vendedor, que sí está disponible en el momento de predicción.
- Calcular la distancia geográfica exacta comprador–vendedor con la tabla de geolocalización.
- Evaluar un esquema de reentrenamiento periódico (ventanas deslizantes) para mitigar el cambio en la distribución de los datos.

---

## 10. Referencias y fuentes
11. Uso de herramientas de IA generativa

- Olist. *Brazilian E-Commerce Public Dataset by Olist*. Kaggle. https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
- Cátedra de Minería de Datos y Aprendizaje Automático, UNLP (2026). Clase 2: *Minería de Datos y Aprendizaje Automático* (CRISP-DM, KDD, EDA, preparación de datos, evaluación de modelos).
- Cátedra de Minería de Datos y Aprendizaje Automático, UNLP (2026). Clase 3: *Árboles de decisión*.
- Cátedra de Minería de Datos y Aprendizaje Automático, UNLP (2026). Clase 4: *Métricas de evaluación – Ensembles*.
- Cátedra de Minería de Datos y Aprendizaje Automático, UNLP (2026). Clase 5: *Balance de clases – Selección de características – Sistemas de recomendación*.
- Cátedra de Minería de Datos y Aprendizaje Automático, UNLP (2026). Clase 7: *Modelos lineales (Regresión Lineal y Logística)*.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://scikit-learn.org
- Chen, T. y Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD*, 785–794.

---

## 11. Uso de herramientas de IA generativa

Siguiendo la pauta de la cátedra, dejamos registrado cómo usamos IA generativa en el trabajo. Usamos Claude (Anthropic) como asistente durante el desarrollo, principalmente para:

- consultar dudas de código en pandas, scikit-learn, XGBoost y Plotly, y resolver errores de ejecución;
- revisar los notebooks y señalar posibles problemas metodológicos. por ejemplo, verificar que el historial del vendedor no usara información posterior a la compra;
- discutir alternativas antes de decidir (pesos de clase o SMOTE, partición aleatoria o temporal, F1 o F2 para el umbral);
- ordenar y corregir la redacción del informe y preparar el coloquio.

Las decisiones del trabajo las tomamos nosotras. Ejecutamos todos los notebooks, revisamos cada salida y comprobamos que los números del informe coincidan con los resultados. Cuando una sugerencia no se sostenía con los datos la descartamos; por ejemplo, una primera versión que excluía los pedidos con reseña previa a la entrega dejaba afuera el 70 % de los atrasados, y la reemplazamos por la definición del momento de predicción.

---

## Anexo A, Notebooks y reproducibilidad

El código se encuentra en el repositorio `Proyecto-Mineria-de-datos/` y se ejecuta en orden:

| Notebook | Contenido | Salida |
|---|---|---|
| `01_carga_y_traduccion.ipynb` | Carga de las 7 tablas, traducción y controles | `data/procesado/*_traducida.csv` |
| `02_preparacion_datos.ipynb` | Variable objetivo, población, momento de predicción, construcción de atributos, historial del vendedor | `base_consolidada.csv` (95.603 × 57) |
| `03_eda.ipynb` | Calidad, univariado, bivariado, correlaciones, multivariado | Figuras `03_*` y `diccionario_variables.csv` |
| `04_preprocesamiento.ipynb` | Inválidos, selección de variables, partición temporal, imputación, log, escalado, codificación | `base_preprocesada.csv` (95.116 × 65) |
| `05_modelado.ipynb` | 21 configuraciones, validación cruzada temporal, umbral F2, evaluación en prueba, importancia | Figuras `05_*` |

Funciones reutilizables en `src/` (`preparacion.py`, `variables.py`, `utils.py`, `diccionarios.py`). Dependencias en `requirements.txt`. Las figuras se encuentran en `informe/figuras/`. Semilla aleatoria fija (`random_state=13`) en todos los modelos.

## Anexo B, Correspondencia con los incisos del enunciado

| Inciso del enunciado | Sección del informe | Notebook |
|---|---|---|
| 1. EDA detallando las características de cada variable | 2 y 4 | 03 |
| 2. Preparación del dataset (nulos, transformación de variables, etc.) | 3 y 5 | 01, 02 y 04 |
| 3. Aplicación de técnicas y medición con las métricas del curso | 6 y 7 | 05 |
| 3.a. Al menos 5 ejecuciones con distintos hiperparámetros por técnica | 6.3 y 6.4 (21 configuraciones: 5, 6, 5 y 5) | 05 |
| 4 y 5. Incisos extra para grupos de 3 o 4 integrantes | No corresponde (grupo de 2 integrantes) | — |
