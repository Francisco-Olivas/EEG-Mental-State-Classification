import sys
import numpy as np
import time
import joblib
from PyQt5.QtWidgets import QApplication, QWidget
from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtCore import QTimer

from scipy.fftpack import fft
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from brainflow.data_filter import DataFilter, DetrendOperations, FilterTypes

# === Cargar modelo ===
rf_model = joblib.load('modelo_random_forest.pkl')  # o modelo_svm.pkl si prefieres

# === Configuración BrainFlow ===
params = BrainFlowInputParams()
params.serial_port = 'COM9'
board_id = BoardIds.CYTON_DAISY_BOARD.value
board = BoardShim(board_id, params)

# === Extracción de features ===
def extract_features_from_window(window):
    features = []
    for channel_data in window:
        DataFilter.detrend(channel_data, DetrendOperations.CONSTANT.value)
        DataFilter.perform_bandpass(channel_data, 128, 1.0, 45.0, 4, FilterTypes.BUTTERWORTH.value, 0)
        DataFilter.perform_bandstop(channel_data, 128, 50.0, 52.0, 2, FilterTypes.BUTTERWORTH.value, 0)
        DataFilter.perform_bandstop(channel_data, 128, 60.0, 62.0, 2, FilterTypes.BUTTERWORTH.value, 0)
        fft_vals = np.abs(fft(channel_data))
        features.append(np.mean(fft_vals))
    return np.array(features).reshape(1, -1)

# === Interfaz gráfica con PyQt5 ===
class EEGWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EEG Clasificación en Tiempo Real")
        self.resize(400, 400)
        self.update_color("gris")

    def update_color(self, estado):
        palette = QPalette()
        if estado == "relajacion":
            palette.setColor(QPalette.Window, QColor(0, 0, 255))  # Azul
        elif estado == "concentración":
            palette.setColor(QPalette.Window, QColor(255, 0, 0))  # Rojo
        else:
            palette.setColor(QPalette.Window, QColor(200, 200, 200))  # Gris
        self.setPalette(palette)
        self.setAutoFillBackground(True)

# === Aplicación PyQt + clasificación en tiempo real ===
class EEGApp:
    def __init__(self):
        self.app = QApplication(sys.argv)
        self.window = EEGWindow()

        BoardShim.enable_dev_board_logger()
        board.prepare_session()
        board.start_stream()
        time.sleep(3)  # Esperar que se acumulen datos

        self.timer = QTimer()
        self.timer.timeout.connect(self.classify_and_update)
        self.timer.start(500)  # cada 500 ms

        self.window.show()
        self.app.exec_()

    def classify_and_update(self):
        data = board.get_current_board_data(128)
        eeg_channels = board.get_eeg_channels(board_id)
        if len(eeg_channels) >= 16:
            signal_window = data[eeg_channels[:16], :]
            features = extract_features_from_window(signal_window)
            pred = rf_model.predict(features)[0]  # 'relajacion' o 'accion'
            print(" Predicción:", pred)
            self.window.update_color(pred)

    def close(self):
        self.timer.stop()
        board.stop_stream()
        board.release_session()

# === Ejecutar ===
try:
    EEGApp()
except KeyboardInterrupt:
    print(" Interrumpido por el usuario.")
    board.stop_stream()
    board.release_session()
