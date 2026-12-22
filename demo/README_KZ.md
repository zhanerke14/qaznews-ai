# QazNews AI Demo

Соңғы іске қосуда алынған `QazNews_03B_results.zip` архивін app.py қасына көшіріңіз (бастапқы ZIP немесе Kaggle-дегі өзіміздің соңғы артефактілерден қалпына келтірілген архив; ішінде svm_audited.joblib және metadata_03b.json болуы керек).

```bash
cd demo
python -m pip install -r requirements.txt
python app.py
```

Модель қайта оқытылмайды. SHA-256 арқылы checkpoint тексеріледі. SVM шешім ұпайлары ықтималдықтар емес. Бұл қолданба жаңалықтың шынайылығын тексермейді. Жеке деректерді енгізбеңіз.

![Интерфейс](QazNews_AI_Demo.png)
