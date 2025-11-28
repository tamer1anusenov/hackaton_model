# threshold_tuning.py

import numpy as np
from sklearn.metrics import fbeta_score, confusion_matrix

def tune_thresholds(y_val, y_val_proba):
    """
    Подбор оптимальных порогов:
    - лучший F2
    - лучший Recall при ограничении FPR <= 0.01
    """

    thresholds = np.linspace(0, 0.5, 501)

    best_f2 = -1
    best_f2_thr = None

    best_rec_fpr01 = -1
    best_fpr01_thr = None

    for thr in thresholds:
        preds = (y_val_proba >= thr).astype(int)

        f2 = fbeta_score(y_val, preds, beta=2)

        tn, fp, fn, tp = confusion_matrix(y_val, preds).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0

        if f2 > best_f2:
            best_f2 = f2
            best_f2_thr = thr

        if fpr <= 0.01 and rec > best_rec_fpr01:
            best_rec_fpr01 = rec
            best_fpr01_thr = thr

    return best_f2_thr, best_fpr01_thr
