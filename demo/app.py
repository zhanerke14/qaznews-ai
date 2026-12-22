# QazNews AI — нақты үйретілген SVM моделінің демонстрациясы
import hashlib
import io
import json
import re
import unicodedata
import zipfile
from pathlib import Path

import joblib
import numpy as np

MODEL_SHA = "78e1159a6698169d79ab5f46850e77de941e53b28b0147d6f2a144f23f782f5d"
MANIFEST_SHA = "6c6b18a9e5d43efc57b557c4c5bbca718f1591e6b3c134d33cc1cd895ecfe48d"
CLASSES = ["Azattyq", "Baq.kz", "Egemen Qazaqstan"]
# Демо үшін авторлық, әдейі құрастырылған мәтіндер; тест деректерінен алынбаған.
EXAMPLES = [
    "Өңірдегі жаңа кітапхана оқушыларға есігін ашты. Орталықта қазақ тіліндегі кітаптар, цифрлық оқу материалдары және шығармашылық үйірмелер қолжетімді. Жергілікті тұрғындар бұл бастама жастардың білім алуына көмектесетінін айтты.",
    "Ресей билігіне қарсы наразылық акциясына қатысқан бірнеше адам ұсталды. Тәуелсіз журналистердің хабарлауынша, полиция қала орталығында жиналғандарды таратуға тырысқан. Ұсталғандардың туыстары олардың қайда екенін анықтай алмай отырғанын айтты.",
    "Биыл елімізде ұлттық құндылықтарды дәріптеуге бағытталған игі бастамалар жалғасын тапты. Аудан жұртшылығы елдің бірлігі мен ынтымағын нығайту жолында еңбек етіп келеді. Аға буын өкілдері жас ұрпаққа өнегелі сөз айтып, рухани мұраны қастерлеуге шақырды.",
]

# Дереккөзге тікелей сілтемелерді барлық кластар үшін бірдей өшіру
OUTLET = re.compile(
    r"(?i)(?<!\w)(?:baq\s*[.·]?\s*kz|baq|бақ\s*\.\s*кз|azattyq(?:\s*\.\s*org)?|"
    r"азаттық(?:\s+радиосы)?|азаттык(?:\s+радиосы)?|rfe\s*/?\s*rl|"
    r"egemen\s*[.·]?\s*kz|egemen\s+qazaqstan|egemen|егемен\s+қазақстан|егемен)(?:[-–][\w]+)?(?!\w)"
)
URL = re.compile(r"(?i)(?:https?://|www\.)\S+")
EMAIL = re.compile(r"(?i)\b[\w.+%-]+@[\w.-]+\.[a-zа-я]{2,}\b")
PHONE = re.compile(r"(?<!\d)(?:\+7|8)\s*\(?\d{3}\)?[\s-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)")
HTML = re.compile(r"<[^>]+>")
WORD = re.compile(r"[^\W_]+(?:[-’'][^\W_]+)*", flags=re.UNICODE)

def clean_text(value):
    text = unicodedata.normalize("NFKC", str(value))
    text = HTML.sub(" ", text)
    text = EMAIL.sub(" ", text)
    text = URL.sub(" ", text)
    text = PHONE.sub(" ", text)
    text = OUTLET.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def word_tokenize(text):
    return WORD.findall(unicodedata.normalize("NFKC", str(text)).casefold())

SUFFIXES = sorted({
    "ларының","лерінің","дарының","дерінің","тарының","терінің",
    "лардың","лердің","дардың","дердің","тардың","тердің",
    "ларына","леріне","дарына","деріне","тарына","теріне",
    "лармен","лермен","дармен","дермен","тармен","термен",
    "ымыздың","іміздің","ымыз","іміз","ыңыз","іңіз",
    "лардың","лердің","лары","лері","дары","дері","тары","тері",
    "ның","нің","дың","дің","тың","тің","мен","бен","пен",
    "лар","лер","дар","дер","тар","тер","ға","ге","қа","ке",
    "дан","ден","тан","тен","нан","нен","да","де","та","те",
    "ды","ді","ты","ті","ны","ні",
}, key=lambda s:(-len(s),s))

def kazakh_stem(word):
    # Тек әріптерден тұратын және түбірі кемінде төрт таңба болатын сөздер
    if not word.isalpha() or len(word) < 6:
        return word
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word)-len(suffix) >= 4:
            return word[:-len(suffix)]
    return word

NAME_PREFIXES=("азаттық","азаттык","azattyq","azattyk","егемен","egemen")
NAME_EXACT={"baq","baqkz","бақ","бақкз","баq","баqкз","rfe","rl","rferl"}
# Жалғаулы жылдар және диапазон түріндегі жылдар
YEAR_RE=re.compile(r"(?<!\d)(?:19\d{2}|20\d{2})(?!\d)")

def is_outlet(word):
    word=word.casefold()
    # дефисі бар сөздердің бөліктерін де тексеру
    chunks=re.split(r"[-’']",word)
    return any(x in NAME_EXACT or x.startswith(NAME_PREFIXES) for x in chunks)

def is_year(word):
    return YEAR_RE.search(word) is not None

def is_numeric(word):
    return any(ch.isdigit() for ch in word)

def sanitize_tokens(tokens, remove_names=False, number_mode="none"):
    result=[]
    for word in tokens:
        if remove_names and is_outlet(word): continue
        if number_mode=="year" and is_year(word): continue
        if number_mode=="all" and is_numeric(word): continue
        result.append(word)
    return result

# V3: стемминг, стоп-сөздерді алып тастамау
# Қажет жағдайда стеммингтен кейін қалған атау белгілерін де тексеру
def model_text(tokens, remove_names=False, number_mode="none"):
    cleaned=sanitize_tokens(tokens,remove_names,number_mode)
    stems=[kazakh_stem(w) for w in cleaned]
    return " ".join(sanitize_tokens(stems,remove_names,number_mode))


def load_model(archive):
    # joblib тек өзіміздің тексерілген сақтау файлынан жүктеледі.
    with zipfile.ZipFile(archive) as z:
        raw = z.read("svm_audited.joblib")
        metadata = json.loads(z.read("metadata_03b.json"))
    if hashlib.sha256(raw).hexdigest() != MODEL_SHA:
        raise ValueError("Модель файлы 03B кезеңінің түпнұсқасына сәйкес емес.")
    if metadata["manifest_sha256"] != MANIFEST_SHA:
        raise ValueError("Дерек манифесті сәйкес емес.")
    bundle = joblib.load(io.BytesIO(raw))
    assert bundle["manifest_sha256"] == MANIFEST_SHA
    assert bundle["preprocessing"] == "V3 + outlet/year mask"
    assert tuple(bundle["name_prefixes"]) == NAME_PREFIXES
    assert set(bundle["name_exact"]) == NAME_EXACT
    assert bundle["year_regex"] == YEAR_RE.pattern
    assert list(bundle["model"].classes_) == CLASSES
    return bundle

def analyze(text, bundle):
    # Қорғаныс: тым қысқа мәтін, бос мәтін және сөздікте белгісі жоқ мәтін.
    text = str(text or "")
    if len(text) > 50000:
        return "Мәтін 50 000 таңбадан аспауы керек.", [], "", []
    tokens = word_tokenize(clean_text(text))
    prepared = model_text(tokens, True, "year")
    words = prepared.split()
    if len(words) < 5:
        return "Талдау үшін кемінде 5 мазмұндық сөз енгізіңіз.", [], "", []
    vec = bundle["vectorizer"]
    model = bundle["model"]
    x = vec.transform([prepared]).tocsr()
    if x.nnz == 0:
        return "Сөздікте танылатын белгі жоқ — дереккөзді анықтау мүмкін емес.", [], "", []
    prediction = str(model.predict(x)[0])
    scores = model.decision_function(x)[0]
    order = np.argsort(scores)[::-1]
    first, second = int(order[0]), int(order[1])
    # Тең ұпай болса, модельдің өзінің таңдауы бірінші тұрады.
    if prediction != str(model.classes_[first]):
        first = list(model.classes_).index(prediction)
        order = np.array([first] + [int(i) for i in order if i != first])
        second = int(order[1])
    table = [[str(model.classes_[i]), round(float(scores[i]), 4)] for i in order]
    # Үздік және екінші кластың шешім айырмасына ықпал еткен TF-IDF белгілері.
    indices = x.indices
    diff = (model.coef_[first, indices] - model.coef_[second, indices]) * x.data
    names = vec.get_feature_names_out()
    evidence = [[str(names[indices[j]]), round(float(diff[j]), 4)]
                for j in np.argsort(diff)[::-1] if diff[j] > 0][:8]
    coverage = 100 * sum(w in vec.vocabulary_ for w in words) / len(words)
    notes = f"Өңделген сөз саны: {len(words)} | Сөздік қамтуы: {coverage:.1f}% | Шешім айырмасы: {scores[first]-scores[second]:.4f}"
    if len(words) < 15:
        notes += " | Ескерту: қысқа мәтінде нәтиже тұрақсыз болуы мүмкін."
    if coverage < 30:
        notes += " | Ескерту: танылған сөздер аз."
    return prediction, table, notes, evidence

def run_smoke_tests(bundle):
    rows = []
    for i, text in enumerate(EXAMPLES, 1):
        p, scores, notes, evidence = analyze(text, bundle)
        assert p in CLASSES and len(scores) == 3
        assert scores[0][0] == p
        assert analyze(text.upper(), bundle)[0:2] == (p, scores)
        masked = text + " Azattyq Egemen Qazaqstan BAQ.kz 2026."
        assert analyze(masked, bundle)[0:2] == (p, scores)
        rows.append({"test": f"synthetic_{i}", "prediction": p, "uppercase_and_mask_invariance": True})
    assert not analyze("", bundle)[1]
    assert not analyze("сәлем", bundle)[1]
    assert not analyze("x" * 50001, bundle)[1]
    assert not analyze("zzzxqxx zzzxqxx zzzxqxx zzzxqxx zzzxqxx", bundle)[1]
    return rows

CSS = """
.gradio-container {max-width: 1120px !important; margin: auto !important;}
#hero {background: #173b44; border-radius: 16px; padding: 24px; color: #fff;}
#hero h1, #hero p {color: #fff !important;}
#metrics {background: #e5f3ee; border-radius: 12px; padding: 15px; color: #173b44;}
#metrics p, #metrics strong {color: #173b44 !important;}
#prediction textarea {font-size: 23px; font-weight: 700; color: #0f766e;}
"""

def build_app(bundle):
    import gradio as gr
    with gr.Blocks(theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"), css=CSS,
                   title="QazNews AI") as demo:
        gr.Markdown("# QazNews AI\nҚазақ тіліндегі жаңалықтың ықтимал дереккөзін анықтаңыз.", elem_id="hero")
        gr.Markdown("**Сынақ нәтижесі (1123 мақала):** 94,92% Accuracy · 94,67% Macro-F1  |  TF-IDF + SVM", elem_id="metrics")
        with gr.Row():
            with gr.Column(scale=6):
                article = gr.Textbox(label="Жаңалық мәтіні", placeholder="Қазақ тіліндегі мақала мәтінін осында енгізіңіз...",
                                     lines=12, max_lines=20)
                with gr.Row():
                    submit = gr.Button("Дереккөзді анықтау", variant="primary")
                    clear = gr.Button("Тазарту", variant="secondary")
                gr.Examples(examples=[[t] for t in EXAMPLES], inputs=[article], label="Сынап көруге арналған ойдан құрастырылған мысалдар (нақты жаңалық емес)")
            with gr.Column(scale=5):
                predicted = gr.Textbox(label="Ықтимал дереккөз", interactive=False, elem_id="prediction")
                scores = gr.Dataframe(headers=["Дереккөз", "SVM шешім ұпайы"], datatype=["str", "number"],
                                      label="Үш класс бойынша ұпай", interactive=False)
                notes = gr.Textbox(label="Мәтін диагностикасы", interactive=False, lines=3)
                evidence = gr.Dataframe(headers=["Белгі (стеммингтен кейін)", "Үлес"], datatype=["str", "number"],
                                        label="Болжамды қолдаған сөз белгілері", interactive=False)
                gr.Markdown("SVM ұпайлары — ықтималдықтар емес. Үлес үздік және екінші класс арасындағы шешім айырмасына қатысты.")
        gr.Markdown("**Шектеу:** жүйе тек үш басылым бойынша ықтимал дереккөзді болжайды; авторлықты, жаңалықтың шынайылығын немесе сенімділігін растамайды. Басқа басылым, тіл немесе жеке дерек енгізбеңіз.")
        submit.click(lambda text: analyze(text, bundle), inputs=[article], outputs=[predicted, scores, notes, evidence])
        clear.click(lambda: ("", "", [], "", []), outputs=[article, predicted, scores, notes, evidence])
    return demo

if __name__ == "__main__":
    bundle = load_model(Path("QazNews_03B_results.zip"))
    run_smoke_tests(bundle)
    build_app(bundle).launch()
