import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("dataset_opiniones_.csv")

# 1. Exploración inicial
print("Nulos por columna:\n", df.isnull().sum(), "\n")
print("Comentarios por área:\n", df["area"].value_counts(), "\n")
print("Comentarios por polaridad:\n", df["polaridad_referencia"].value_counts(), "\n")
promedio_palabras = df["comentario"].astype(str).apply(lambda x: len(x.split())).mean()
print(f"Promedio de palabras por comentario: {promedio_palabras:.2f}\n")

# 2. Limpieza y lematización
stopwords_es = {
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por",
    "un", "para", "con", "no", "una", "su", "al", "lo", "como", "más", "mas",
    "pero", "sus", "le", "ya", "o", "este", "sí", "si", "porque", "esta",
    "entre", "cuando", "muy", "sin", "sobre", "también", "tambien", "me",
    "hasta", "hay", "donde", "quien", "desde", "todo", "nos", "durante",
    "todos", "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante",
    "ellos", "e", "esto", "mí", "mi", "antes", "algunos", "qué", "unos",
    "yo", "otro", "otras", "otra", "él", "tanto", "esa", "estos", "mucho",
    "quienes", "nada", "muchos", "cual", "poco", "ella", "estar", "estas",
    "algunas", "algo", "nosotros", "mis", "tú", "tu", "te", "ti", "tus",
    "ellas", "nosotras", "vosotros", "vosotras", "os", "esos", "esas",
    "son", "es", "ser", "haber", "tener", "hacer", "ir", "dar", "ver",
    "poder", "decir", "cada", "vez", "días", "dias"
}

lemma_map = {
    "clases": "clase", "exámenes": "examen", "examenes": "examen",
    "aires": "aire", "acondicionados": "acondicionado", "semanas": "semana",
    "archivos": "archivo", "bases": "base", "datos": "dato", "científicas": "científico",
    "dudas": "duda", "equipos": "equipo", "actualizados": "actualizado",
    "correos": "correo", "libros": "libro", "físicos": "físico",
    "prácticas": "práctica", "practicas": "práctica", "laboratorios": "laboratorio",
    "computación": "computación", "computacion": "computación",
    "docentes": "docente", "profesores": "profesor", "estudiantes": "estudiante",
    "horarios": "horario", "salones": "salón", "aulas": "aula", "sillas": "silla",
    "mesas": "mesa", "proyectores": "proyector", "redes": "red", "conexiones": "conexión",
    "trámites": "trámite", "tramites": "trámite", "solicitudes": "solicitud",
    "respuestas": "respuesta", "atenciones": "atención", "servicios": "servicio",
    "fallas": "falla", "caídas": "caída", "caidas": "caída", "problemas": "problema",
    "explican": "explicar", "explica": "explicar", "funcionan": "funcionar",
    "funciona": "funcionar", "responden": "responder", "responde": "responder",
    "tardan": "tardar", "tarda": "tardar", "demoran": "demorar", "demora": "demorar",
    "mejoran": "mejorar", "mejora": "mejorar", "cumplen": "cumplir", "cumple": "cumplir",
    "amables": "amable", "rápidos": "rápido", "rapidos": "rápido",
    "lentas": "lento", "lentos": "lento", "buenas": "bueno", "buenos": "bueno",
    "malas": "malo", "malos": "malo", "actuales": "actual", "útiles": "útil",
    "utiles": "útil", "fáciles": "fácil", "faciles": "fácil",
    "difíciles": "difícil", "dificiles": "difícil"
}

def lematizar_es(palabra):
    if palabra in lemma_map:
        return lemma_map[palabra]
    if len(palabra) > 4 and palabra.endswith("es"):
        return palabra[:-2]
    if len(palabra) > 3 and palabra.endswith("s") and not palabra.endswith(("us", "is")):
        return palabra[:-1]
    return palabra

def limpiar_texto(texto):
    t = str(texto).lower()
    t = re.sub(r"http\S+|www\.\S+", "", t)
    t = re.sub(r"\d+", "", t)
    t = re.sub(r"[^\w\sáéíóúüñ]", " ", t)
    tokens = [lematizar_es(tok) for tok in t.split()]
    tokens = [tok for tok in tokens if tok not in stopwords_es and len(tok) > 1]
    return " ".join(tokens)

df["texto_limpio"] = df["comentario"].apply(limpiar_texto)
print(
    "Comparación de 5 comentarios:\n",
    df[["comentario", "texto_limpio"]].head(5).to_string(index=False),
    "\n"
)

# 3. TF-IDF (unigramas y bigramas)
vec = TfidfVectorizer(ngram_range=(1, 2))
X = vec.fit_transform(df["texto_limpio"])
terms = np.array(vec.get_feature_names_out())

neg_mask = (df["polaridad_referencia"] == "Negativa").values
neg_scores = np.asarray(X[neg_mask].mean(axis=0)).ravel()
top15_idx = neg_scores.argsort()[::-1][:15]
top15_df = pd.DataFrame({"termino": terms[top15_idx], "tfidf": neg_scores[top15_idx]})
print("Top 15 términos en negativos:\n", top15_df.to_string(index=False), "\n")

for area in df["area"].unique():
    m = (df["area"] == area).values
    sc = np.asarray(X[m].mean(axis=0)).ravel()
    top5 = sc.argsort()[::-1][:5]
    print(f"Área '{area}':", [(terms[i], round(float(sc[i]), 4)) for i in top5])

# 4. Análisis de sentimiento por lexicón
pos_words = {
    "excelente": 2, "bueno": 1, "buen": 1, "claridad": 1, "práctico": 1,
    "rápido": 1, "amable": 2, "actualizado": 1, "gusta": 1, "disponibl": 1,
    "dominio": 1, "motiva": 1, "investigar": 1, "silenciosa": 1, "cómoda": 1,
    "intuitiva": 1, "fácil": 1, "ayudan": 1, "mejorar": 1, "seguro": 1,
    "iluminación": 1, "funcionó": 1, "acompañamiento": 1, "fomenta": 1,
    "atendieron": 1, "climatización": 1, "limpieza": 1, "dinámica": 1,
    "participativa": 1, "permite": 1, "calidad": 1, "profesional": 1,
    "enriquecer": 1, "resolución": 1, "paciencia": 1, "útil": 1, "integrar": 1,
    "mantenimiento": 1, "disposición": 1, "orientar": 1
}
neg_words = {
    "cae": -2, "frustrante": -2, "funcionan": -2, "falta": -1, "mejorar": -1,
    "entiendo": -2, "demasiado": -1, "responder": -1, "duda": -1, "nadie": -2,
    "esperando": -1, "excesivamente": -1, "larga": -1, "necesitan": -1,
    "urgente": -1, "problema": -1, "pequeño": -1, "pésima": -2, "inestable": -2,
    "mal": -2, "perder": -1, "demasiada": -1, "poca": -1, "retraso": -1,
    "faltan": -1, "error": -2, "frecuente": -1, "deteriorada": -1, "incómoda": -1,
    "desactualizado": -2, "nunca": -2, "ruido": -1, "interrumpe": -1,
    "precio": -1, "alto": -1, "cargando": -1, "infinitamente": -2, "apena": -1,
    "ve": -1, "confusa": -1, "contradictoria": -1, "imposible": -2
}

def predict_lexicon(text):
    toks = [lematizar_es(w) for w in re.findall(r"\w+", str(text).lower())]
    score = sum(pos_words.get(w, 0) + neg_words.get(w, 0) for w in toks)
    return "Positiva" if score > 0 else ("Negativa" if score < 0 else "Neutra")

df["pred_lexicon"] = df["comentario"].apply(predict_lexicon)
acc = accuracy_score(df["polaridad_referencia"], df["pred_lexicon"])
print(f"\nAccuracy: {acc:.2%}")
print(classification_report(df["polaridad_referencia"], df["pred_lexicon"], zero_division=0))