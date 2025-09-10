import pandas as pd
import numpy as np
from scipy.fftpack import fft
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report
import joblib

# Función para extraer features (media abs. de FFT) por canal
def extract_features_from_window(window):
    features = []
    for channel_data in window:
        fft_vals = np.abs(fft(channel_data))
        features.append(np.mean(fft_vals))
    return features  # 1 valor por canal (electrodo)

# Cargar archivo y extraer múltiples ventanas como muestras
def cargar_y_extraer_muestras(path, etiqueta, window_size=128, step=64):
    df = pd.read_csv(path, header=None)
    df_clean = df.iloc[1:-2].astype(float).values  # electrodo x muestra

    n_channels, n_samples = df_clean.shape
    muestras = []
    etiquetas = []

    for start in range(0, n_samples - window_size, step):
        window = df_clean[:, start:start + window_size]
        features = extract_features_from_window(window)
        muestras.append(features)
        etiquetas.append(etiqueta)

    return np.array(muestras), np.array(etiquetas)

# Cargar datos de ambos archivos
X_rel, y_rel = cargar_y_extraer_muestras('7-FINALC-1754004251765.csv', 'relajacion')
X_acc, y_acc = cargar_y_extraer_muestras('7-FINALO-1754004136917.csv', 'concentración')

# Unir datos
X = np.vstack((X_rel, X_acc))
y = np.concatenate((y_rel, y_acc))

# Dividir para evaluación
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.3, random_state=42)

# ------------------ Entrenar modelos ------------------

# Random Forest
rf_model = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=100, random_state=42))
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

print("\n Random Forest:")
print(classification_report(y_test, rf_preds))

# SVM
svm_model = make_pipeline(StandardScaler(), SVC(kernel='rbf'))
svm_model.fit(X_train, y_train)
svm_preds = svm_model.predict(X_test)

print("\n SVM:")
print(classification_report(y_test, svm_preds))

# Guardar modelos
joblib.dump(rf_model, 'modelo_random_forest.pkl')
joblib.dump(svm_model, 'modelo_svm.pkl')

print("\n Modelos entrenados, evaluados y guardados.")
