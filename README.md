
PROYECTO: ANÁLISIS DE OPINIONES ESTUDIANTILES CON NLP (PYTHON)
Autor / Repositorio: Jhosek Diaz (https://github.com/jhosekdiaz02-rgb/analisis-opiniones-Jhosek-diaz)

1. ARCHIVOS PRINCIPALES
- analisis.py: Script principal en Python que carga los datos, limpia y lematiza los comentarios en español, calcula los términos más relevantes con TF-IDF (unigramas y bigramas) y clasifica el sentimiento usando un lexicón.
- dataset_opiniones.csv: Archivo de datos con 60 comentarios estudiantiles y las columnas: id, area, comentario y polaridad_referencia.
- informe_analisis_opiniones_nlp.docx (y su versión en PDF): Documento con la portada, desarrollo del análisis, gráfica de términos negativos, explicación de errores, recomendaciones y declaratoria de uso de IA.

2. CÓMO FUNCIONA EL SCRIPT (analisis.py)
- Paso 1 - Carga y exploración inicial: Lee "dataset_opiniones.csv" con pandas y muestra valores nulos, cantidad de comentarios por área y por polaridad, además del promedio de palabras por comentario.
- Paso 2 - Limpieza y lematización: Convierte el texto a minúsculas, elimina enlaces, números y signos de puntuación, filtra palabras vacías (stopwords) en español y normaliza palabras a su forma base/lema mediante un diccionario y reglas de plurales.
- Paso 3 - TF-IDF (unigramas y bigramas): Mide la importancia de palabras y pares de palabras, destacando los términos con mayor peso en los comentarios negativos y los principales por cada área universitaria.
- Paso 4 - Análisis de sentimiento por lexicón: Asigna puntuaciones positivas o negativas a los tokens del comentario para predecir "Positiva", "Negativa" o "Neutra", comparando luego contra "polaridad_referencia" con accuracy y reporte de clasificación.

3. CÓMO EJECUTARLO EN PYTHON LOCAL
1. Coloca "analisis.py" y "dataset_opiniones.csv" en la misma carpeta (por ejemplo, tu carpeta de trabajo o la carpeta "python jhosek").
2. Asegúrate de tener instaladas las librerías necesarias: pandas, numpy y scikit-learn.
3. Abre una terminal/consola en esa carpeta y ejecuta:
   python analisis.py
   (o "py analisis.py" en Windows).
