# QazNews AI — 04. LSTM нәтижелері

- Train: 8980; Validation: 1123; Test: 1123 (бағаланған жоқ).
- Архитектура: Embedding(128) → BiLSTM(hidden=64) → Dropout → Linear(3).
- Сөздік көлемі: 20000; MAX_LEN=512; validation-та қысқарған мәтіндер: 10.24%.
- Үздік эпоха: 7; өткізілген эпохалар: 10.
- Validation Accuracy: 0.8655.
- Validation Macro-F1: 0.8620.
- Validation Macro-Precision: 0.8641.
- Validation Macro-Recall: 0.8604.
- SVM (03B D) Macro-F1: 0.9440; айырмашылық: -8.19 пайыздық тармақ.
- Оқу уақыты (validation-ты қоса): 63.37 сек. Құрылғы: cuda.

Ескерту: мәтіннің ортасын қысқарту мағыналық ақпараттың жоғалуына әкелуі мүмкін.
Сөздік тек train-де құрылды, validation арқылы үздік эпоха таңдалды.
GPU мен бағдарламалық нұсқаларға байланысты нәтиже аздап өзгеруі мүмкін.
