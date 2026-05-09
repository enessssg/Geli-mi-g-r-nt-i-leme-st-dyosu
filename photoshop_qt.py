#!/usr/bin/env python3
"""
🎨 Görüntü İşleme Stüdyosu — PyQt5 + OpenCV
Gaussian Blur, CLAHE, Kenar Tespiti, Morfoloji ve daha fazlası
"""

import sys
import cv2
import numpy as np
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QSpinBox, QDoubleSpinBox,
    QComboBox, QTabWidget, QScrollArea, QFileDialog, QSplitter,
    QFrame, QGroupBox, QGridLayout, QStatusBar, QToolBar, QAction,
    QCheckBox, QSizePolicy, QMessageBox, QRubberBand
)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer, QSize, QRect
from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QFont, QIcon

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

# ─── DARK THEME QSS ───────────────────────────────────────────────────────────
DARK_QSS = """
* { font-family: 'Segoe UI', Arial; font-size: 13px; color: #e6edf3; }
QMainWindow, QDialog { background: #0d1117; }
QWidget { background: #0d1117; }
QFrame { background: #161b22; border-radius: 8px; }

QGroupBox {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    margin-top: 12px;
    padding: 8px;
    font-weight: bold;
    color: #4fc3f7;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; top: -6px; }

QPushButton {
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 14px;
    color: #e6edf3;
    font-weight: 600;
}
QPushButton:hover { background: #30363d; border-color: #4fc3f7; color: #4fc3f7; }
QPushButton:pressed { background: #0d1117; }
QPushButton#btnApply {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #1565c0, stop:1 #0288d1);
    border: none; color: white; font-weight: bold; padding: 8px 20px;
}
QPushButton#btnApply:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #1976d2, stop:1 #039be5); }
QPushButton#btnReset {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #b71c1c, stop:1 #c62828);
    border: none; color: white; font-weight: bold;
}
QPushButton#btnReset:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #c62828, stop:1 #d32f2f); }
QPushButton#btnOpen {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #1b5e20, stop:1 #2e7d32);
    border: none; color: white; font-weight: bold; padding: 8px 20px;
}
QPushButton#btnOpen:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #2e7d32, stop:1 #388e3c); }
QPushButton#btnSave {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #4a148c, stop:1 #6a1b9a);
    border: none; color: white; font-weight: bold; padding: 8px 20px;
}
QPushButton#btnSave:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #6a1b9a, stop:1 #7b1fa2); }

QSlider::groove:horizontal {
    height: 5px; background: #30363d; border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #4fc3f7; border-radius: 7px;
    width: 14px; height: 14px; margin: -5px 0;
}
QSlider::sub-page:horizontal { background: #4fc3f7; border-radius: 3px; }

QComboBox {
    background: #21262d; border: 1px solid #30363d; border-radius: 5px; padding: 4px 8px;
}
QComboBox::drop-down { border: none; }
QComboBox QAbstractItemView { background: #161b22; border: 1px solid #30363d; }

QSpinBox, QDoubleSpinBox {
    background: #21262d; border: 1px solid #30363d; border-radius: 5px; padding: 4px;
}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    background: #30363d; border: none; width: 16px;
}

QTabWidget::pane { border: 1px solid #30363d; border-radius: 0 8px 8px 8px; background: #161b22; }
QTabBar::tab {
    background: #21262d; border: 1px solid #30363d;
    padding: 7px 12px; margin-right: 2px;
    border-top-left-radius: 5px; border-top-right-radius: 5px;
    color: #8b949e;
}
QTabBar::tab:selected { background: #161b22; border-bottom-color: #161b22; color: #4fc3f7; font-weight: bold; }
QTabBar::tab:hover { color: #e6edf3; }

QScrollArea { border: none; background: #0d1117; }
QScrollBar:vertical { background: #161b22; width: 8px; border-radius: 4px; }
QScrollBar::handle:vertical { background: #30363d; border-radius: 4px; min-height: 20px; }
QScrollBar:horizontal { background: #161b22; height: 8px; border-radius: 4px; }
QScrollBar::handle:horizontal { background: #30363d; border-radius: 4px; }

QStatusBar { background: #010409; border-top: 1px solid #30363d; color: #8b949e; }
QLabel#infoLabel { color: #8b949e; font-size: 12px; }
"""

# ─── GAUSSİAN GRAFİK WİDGET ──────────────────────────────────────────────────
class GaussianGraphWidget(FigureCanvasQTAgg):
    """Gerçek zamanlı Gaussian çekirdeği 1D eğrisi + 2D ısı haritası."""
    def __init__(self):
        fig = Figure(figsize=(3.2, 3.6), facecolor="#0d1117", tight_layout=True)
        super().__init__(fig)
        self.ax1 = fig.add_subplot(211)  # 1D eğri
        self.ax2 = fig.add_subplot(212)  # 2D kernel
        self._style()
        self.update_graph(5, 1.0)

    def _style(self):
        for ax in (self.ax1, self.ax2):
            ax.set_facecolor("#0d1117")
            ax.tick_params(colors="#8b949e", labelsize=7)
            for sp in ax.spines.values():
                sp.set_edgecolor("#30363d")

    def update_graph(self, ksize: int, sigma: float):
        k = int(ksize) | 1
        if sigma <= 0:
            sigma = 0.3 * ((k - 1) / 2 - 1) + 0.8  # OpenCV default
        # 1D Gaussian
        half = k // 2
        x = np.arange(-half, half + 1)
        g1d = np.exp(-(x ** 2) / (2 * sigma ** 2))
        g1d /= g1d.sum()
        # 2D kernel
        g2d = np.outer(g1d, g1d)

        self.ax1.clear()
        self.ax1.set_facecolor("#0d1117")
        self.ax1.fill_between(x, g1d, alpha=0.4, color="#4fc3f7")
        self.ax1.plot(x, g1d, color="#4fc3f7", linewidth=2, marker="o", markersize=3)
        self.ax1.set_title(f"1D Gaussian  k={k}  σ={sigma:.2f}",
                           color="#8b949e", fontsize=8, pad=4)
        self.ax1.set_xlabel("Piksel offset", color="#8b949e", fontsize=7)
        self.ax1.set_ylabel("Ağırlık", color="#8b949e", fontsize=7)
        self.ax1.tick_params(colors="#8b949e", labelsize=7)
        for sp in self.ax1.spines.values(): sp.set_edgecolor("#30363d")

        self.ax2.clear()
        self.ax2.imshow(g2d, cmap="plasma", aspect="auto")
        self.ax2.set_title(f"2D Kernel ({k}×{k})", color="#8b949e", fontsize=8, pad=4)
        self.ax2.tick_params(colors="#8b949e", labelsize=7)
        for sp in self.ax2.spines.values(): sp.set_edgecolor("#30363d")

        self.draw()


# ─── YARDIMCI: numpy array → QPixmap ──────────────────────────────────────────
def ndarray_to_pixmap(img: np.ndarray, max_w=None, max_h=None) -> QPixmap:
    if img is None:
        return QPixmap()
    if img.ndim == 2:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    qimg = QImage(img_rgb.data, w, h, w * 3, QImage.Format_RGB888)
    pix = QPixmap.fromImage(qimg)
    if max_w and max_h and (w > max_w or h > max_h):
        pix = pix.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return pix


# ─── HİSTOGRAM WİDGET ─────────────────────────────────────────────────────────
class HistogramWidget(FigureCanvasQTAgg):
    def __init__(self):
        fig = Figure(figsize=(3.5, 2.5), facecolor="#0d1117")
        super().__init__(fig)
        self.ax = fig.add_subplot(111)
        self._style_ax()

    def _style_ax(self):
        self.ax.set_facecolor("#0d1117")
        self.ax.tick_params(colors="#8b949e", labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#30363d")
        self.ax.set_xlabel("Piksel Değeri", color="#8b949e", fontsize=8)
        self.ax.set_ylabel("Frekans", color="#8b949e", fontsize=8)

    def update_histogram(self, img: np.ndarray):
        self.ax.clear()
        self._style_ax()
        if img is None:
            self.draw()
            return
        colors_map = {"b": "#4fc3f7", "g": "#a5d6a7", "r": "#ef9a9a"}
        if img.ndim == 2:
            hist = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten()
            self.ax.fill_between(range(256), hist, alpha=0.8, color="#4fc3f7")
        else:
            for i, (ch, col) in enumerate(colors_map.items()):
                hist = cv2.calcHist([img], [i], None, [256], [0, 256]).flatten()
                self.ax.fill_between(range(256), hist, alpha=0.5, color=col, label=ch.upper())
            self.ax.legend(fontsize=7, facecolor="#161b22", labelcolor="#e6edf3", loc="upper right")
        self.ax.set_xlim(0, 255)
        self.draw()


# ─── ETKİLEŞİMLİ CANVAS (KIRPMA VE SİLME) ─────────────────────────────────────
class InteractiveLabel(QLabel):
    sig_erase = pyqtSignal(int, int, bool) # x, y, is_drawing
    sig_erase_done = pyqtSignal()
    sig_crop = pyqtSignal(int, int, int, int) # x, y, w, h
    sig_color_picked = pyqtSignal(int, int, list)

    def __init__(self, text=""):
        super().__init__(text)
        self.mode = "view"
        self.rubber_band = QRubberBand(QRubberBand.Rectangle, self)
        self.origin = None
        self.zoom = 1.0

    def mousePressEvent(self, event):
        if self.mode == "crop" and event.button() == Qt.LeftButton:
            self.origin = event.pos()
            self.rubber_band.setGeometry(QRect(self.origin, QSize()))
            self.rubber_band.show()
        elif self.mode == "pick_color" and event.button() == Qt.LeftButton:
            x, y = int(event.x() / self.zoom), int(event.y() / self.zoom)
            self.sig_color_picked.emit(x, y, [x,y])
        elif self.mode == "erase" and event.button() == Qt.LeftButton:
            x, y = int(event.x() / self.zoom), int(event.y() / self.zoom)
            self.sig_erase.emit(x, y, False)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.mode == "crop" and self.origin:
            self.rubber_band.setGeometry(QRect(self.origin, event.pos()).normalized())
        elif self.mode == "erase" and (event.buttons() & Qt.LeftButton):
            x, y = int(event.x() / self.zoom), int(event.y() / self.zoom)
            self.sig_erase.emit(x, y, True)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.mode == "crop" and self.origin and event.button() == Qt.LeftButton:
            rect = self.rubber_band.geometry()
            self.rubber_band.hide()
            self.origin = None
            if rect.width() > 5 and rect.height() > 5:
                x, y = int(rect.x() / self.zoom), int(rect.y() / self.zoom)
                w, h = int(rect.width() / self.zoom), int(rect.height() / self.zoom)
                self.sig_crop.emit(x, y, w, h)
        elif self.mode == "pick_color" and event.button() == Qt.LeftButton:
            x, y = int(event.x() / self.zoom), int(event.y() / self.zoom)
            self.sig_color_picked.emit(x, y, [x,y])
        elif self.mode == "erase" and event.button() == Qt.LeftButton:
            self.sig_erase_done.emit()
        super().mouseReleaseEvent(event)

# ─── GÖRÜNTÜ GÖSTERME ALANI ───────────────────────────────────────────────────
class ImageViewer(QScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: #010409; border-radius: 8px;")
        self.label = InteractiveLabel("📂  Görüntü açmak için buraya tıklayın\nveya dosyayı sürükleyip bırakın")
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet("color: #30363d; font-size: 18px; font-weight: bold;")
        self.label.setMinimumSize(500, 400)
        self.setWidget(self.label)
        self.setWidgetResizable(True)
        self._zoom = 1.0

    def set_image(self, img: np.ndarray, zoom=None):
        if img is None:
            return
        if zoom is not None:
            self._zoom = zoom
        h, w = img.shape[:2]
        tw = int(w * self._zoom)
        th = int(h * self._zoom)
        pix = ndarray_to_pixmap(img)
        pix = pix.scaled(tw, th, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.label.setPixmap(pix)
        self.label.resize(pix.size())
        self.label.setAlignment(Qt.AlignCenter)
        self.label.zoom = self._zoom


# ─── FİLTRE MOTORU ────────────────────────────────────────────────────────────
class FilterEngine:
    """Tüm görüntü işleme algoritmalarını uygular."""

    @staticmethod
    def gaussian_blur(img, ksize, sigma):
        k = int(ksize) | 1  # tek sayı
        return cv2.GaussianBlur(img, (k, k), sigma)

    @staticmethod
    def median_blur(img, ksize):
        k = int(ksize) | 1
        k = max(1, k)
        return cv2.medianBlur(img, k)

    @staticmethod
    def box_blur(img, ksize):
        k = int(ksize) | 1
        return cv2.blur(img, (k, k))

    @staticmethod
    def bilateral_filter(img, d, sigma_color, sigma_space):
        return cv2.bilateralFilter(img, int(d), float(sigma_color), float(sigma_space))

    @staticmethod
    def hist_equalize(img):
        if img.ndim == 2:
            return cv2.equalizeHist(img)
        else:
            yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

    @staticmethod
    def clahe(img, clip_limit, tile_grid):
        clahe_obj = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
        if img.ndim == 2:
            return clahe_obj.apply(img)
        else:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe_obj.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    @staticmethod
    def sobel_edge(img, axis="xy", ksize=3):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if axis == "x":
            result = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        elif axis == "y":
            result = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
        else:
            sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
            sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
            result = cv2.magnitude(sx, sy)
        return np.uint8(np.clip(np.abs(result), 0, 255))

    @staticmethod
    def canny_edge(img, t1, t2):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.Canny(gray, float(t1), float(t2))

    @staticmethod
    def laplacian_edge(img, ksize):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=int(ksize) | 1)
        return np.uint8(np.clip(np.abs(lap), 0, 255))

    @staticmethod
    def morphology(img, op, shape, ksize, iters):
        shapes = {"Dikdörtgen": cv2.MORPH_RECT, "Elips": cv2.MORPH_ELLIPSE, "Çapraz": cv2.MORPH_CROSS}
        ops = {
            "Erozyon": cv2.MORPH_ERODE, "Genişleme": cv2.MORPH_DILATE,
            "Açma": cv2.MORPH_OPEN, "Kapama": cv2.MORPH_CLOSE,
            "Gradyan": cv2.MORPH_GRADIENT, "Üst Şapka": cv2.MORPH_TOPHAT,
            "Siyah Şapka": cv2.MORPH_BLACKHAT
        }
        k = int(ksize) | 1
        kernel = cv2.getStructuringElement(shapes.get(shape, cv2.MORPH_RECT), (k, k))
        return cv2.morphologyEx(img, ops.get(op, cv2.MORPH_ERODE), kernel, iterations=int(iters))

    @staticmethod
    def threshold(img, method, thresh, max_val, block_size, c_val):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        methods = {
            "Binary": cv2.THRESH_BINARY,
            "Binary Inv": cv2.THRESH_BINARY_INV,
            "Otsu": cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        }
        if method in ["Otsu"]:
            _, result = cv2.threshold(gray, 0, int(max_val), methods[method])
        elif method in ["Adaptive Mean", "Adaptive Gaussian"]:
            adap = cv2.ADAPTIVE_THRESH_MEAN_C if method == "Adaptive Mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
            bs = int(block_size) | 1
            bs = max(3, bs)
            result = cv2.adaptiveThreshold(gray, int(max_val), adap, cv2.THRESH_BINARY, bs, int(c_val))
        else:
            _, result = cv2.threshold(gray, int(thresh), int(max_val), methods.get(method, cv2.THRESH_BINARY))
        return result

    @staticmethod
    def rotate(img, angle):
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1.0)
        return cv2.warpAffine(img, M, (w, h), borderValue=(30, 30, 30, 255) if img.ndim == 4 else (30, 30, 30))

    @staticmethod
    def scale_image(img, fx, fy):
        return cv2.resize(img, None, fx=float(fx), fy=float(fy), interpolation=cv2.INTER_LANCZOS4)

    @staticmethod
    def flip(img, mode):
        modes = {"Yatay": 1, "Dikey": 0, "Her İkisi": -1}
        return cv2.flip(img, modes.get(mode, 1))

    @staticmethod
    def convert_color(img, mode):
        if mode == "Gri Ton":
            if img.ndim == 3:
                return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif mode == "HSV":
            return cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if img.ndim == 3 else img
        elif mode == "LAB":
            return cv2.cvtColor(img, cv2.COLOR_BGR2LAB) if img.ndim == 3 else img
        return img

    @staticmethod
    def quantize(img, bits):
        bits = max(1, int(bits))
        levels = 2 ** bits
        step = max(1, 256 // levels)
        return ((img // step) * step).astype(np.uint8)

    @staticmethod
    def compute_psnr(a, b):
        mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
        if mse == 0:
            return float("inf")
        return 20 * np.log10(255.0 / np.sqrt(mse))


# ─── SLIDER + ETİKET YARDIMCI ─────────────────────────────────────────────────
def make_slider_row(label, lo, hi, val, step=1, double=False):
    """(QGroupBox içinde kullanmak için) slider + değer etiketi döner."""
    row = QWidget()
    hl = QHBoxLayout(row)
    hl.setContentsMargins(0, 0, 0, 0)
    lbl = QLabel(label)
    lbl.setFixedWidth(130)
    slider = QSlider(Qt.Horizontal)
    slider.setMinimum(int(lo * (10 if double else 1)))
    slider.setMaximum(int(hi * (10 if double else 1)))
    slider.setValue(int(val * (10 if double else 1)))
    slider.setSingleStep(step)
    val_lbl = QLabel(f"{val:.1f}" if double else str(val))
    val_lbl.setFixedWidth(45)
    val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    val_lbl.setStyleSheet("color: #4fc3f7; font-weight: bold;")

    def on_change(v):
        real = v / 10.0 if double else v
        val_lbl.setText(f"{real:.1f}" if double else str(v))

    slider.valueChanged.connect(on_change)
    hl.addWidget(lbl)
    hl.addWidget(slider)
    hl.addWidget(val_lbl)
    return row, slider


# ─── ANA PENCERE ──────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.original_img = None
        self.working_img = None
        self.history = []
        self.zoom = 1.0
        
        self.cap = None
        self.camera_timer = QTimer()
        self.camera_timer.timeout.connect(self._update_camera_frame)
        self.cloak_bg = None
        self.cloak_hsv_lower = None
        self.cloak_hsv_upper = None
        self.picked_hsv = None
        self.prev_avg_color = None
        self.stable_counter = 0
        
        self.setWindowTitle("🎨 Görüntü İşleme Stüdyosu")
        self.resize(1380, 860)
        self.setAcceptDrops(True)
        self._build_ui()
        self._apply_theme()

    # ── Drag & Drop ────────────────────────────────────────────────────────────
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for url in e.mimeData().urls():
            path = url.toLocalFile()
            if Path(path).suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]:
                self._load_image(path)
                break

    # ── UI ─────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Toolbar
        tb = QToolBar("Ana Araçlar")
        tb.setIconSize(QSize(22, 22))
        tb.setMovable(False)
        tb.setStyleSheet("QToolBar { background:#161b22; border-bottom:1px solid #30363d; padding:4px; spacing:6px; }")
        self.addToolBar(tb)

        btn_open = QPushButton("📂  Aç")
        btn_open.setObjectName("btnOpen")
        btn_open.clicked.connect(self._open_file)

        btn_save = QPushButton("💾  Kaydet")
        btn_save.setObjectName("btnSave")
        btn_save.clicked.connect(self._save_file)

        btn_reset = QPushButton("↺  Sıfırla")
        btn_reset.setObjectName("btnReset")
        btn_reset.clicked.connect(self._reset)

        btn_undo = QPushButton("⟵  Geri Al")
        btn_undo.clicked.connect(self._undo)

        self.zoom_label = QLabel("   🔍 Zoom: 100%")
        self.zoom_label.setStyleSheet("color:#8b949e;")

        btn_zoom_in = QPushButton("+")
        btn_zoom_out = QPushButton("−")
        btn_zoom_in.setFixedWidth(32)
        btn_zoom_out.setFixedWidth(32)
        btn_zoom_in.clicked.connect(lambda: self._set_zoom(self.zoom * 1.25))
        btn_zoom_out.clicked.connect(lambda: self._set_zoom(self.zoom * 0.8))

        for w in [btn_open, btn_save, btn_reset, btn_undo, btn_zoom_out, self.zoom_label, btn_zoom_in]:
            tb.addWidget(w)
            tb.addSeparator() if w in [btn_save, btn_undo] else None

        # Splitter: sol filtre | orta canvas | sağ histogram
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(4)

        # Sol: filtre paneli
        self.filter_tabs = self._build_filter_panel()
        left_scroll = QScrollArea()
        left_scroll.setWidget(self.filter_tabs)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(300)
        left_scroll.setStyleSheet("QScrollArea{border:none;}")
        splitter.addWidget(left_scroll)

        # Orta: görüntü
        center = QWidget()
        cv_layout = QVBoxLayout(center)
        cv_layout.setContentsMargins(8, 8, 8, 8)

        self.viewer_orig = ImageViewer()
        self.viewer_proc = ImageViewer()
        self.viewer_proc.label.setText("⚙️  İşlenmiş görüntü\nFiltre uygulayın")

        view_tabs = QTabWidget()
        view_tabs.addTab(self.viewer_proc, "İşlenmiş")
        view_tabs.addTab(self.viewer_orig, "Orijinal")
        self.viewer_proc.label.sig_crop.connect(self._apply_interactive_crop)
        self.viewer_proc.label.sig_erase.connect(self._apply_interactive_erase)
        self.viewer_proc.label.sig_erase_done.connect(self._erase_done)
        self.viewer_proc.label.sig_color_picked.connect(self._color_picked)
        self._is_erasing = False
        cv_layout.addWidget(view_tabs)

        splitter.addWidget(center)

        # Sağ: histogram + bilgi
        right = self._build_right_panel()
        right.setFixedWidth(300)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)

        self.setCentralWidget(splitter)

        # Status bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status_lbl = QLabel("Hazır — Görüntü yükleyin")
        self.status.addWidget(self.status_lbl)
        self.psnr_lbl = QLabel("")
        self.psnr_lbl.setStyleSheet("color:#a5d6a7; font-weight:bold; margin-right:10px;")
        self.status.addPermanentWidget(self.psnr_lbl)

    # ── Filtre paneli ──────────────────────────────────────────────────────────
    def _build_filter_panel(self):
        tabs = QTabWidget()
        tabs.addTab(self._tab_tools(),    "🖌️ Araçlar")
        tabs.addTab(self._tab_camera(),   "🎥 Kamera & Pelerin")
        tabs.addTab(self._tab_blur(),     "🔵 Bulanık")
        tabs.addTab(self._tab_enhance(),  "🟢 İyileştir")
        tabs.addTab(self._tab_edge(),     "🟡 Kenar")
        tabs.addTab(self._tab_morph(),    "🟠 Morfoloji")
        tabs.addTab(self._tab_thresh(),   "🔴 Eşikleme")
        tabs.addTab(self._tab_geom(),     "⚪ Geometrik")
        tabs.addTab(self._tab_color(),    "🟣 Renk")
        return tabs

    def _tab_tools(self):
        w = QWidget()
        vl = QVBoxLayout(w)

        cb = QGroupBox("Kırpma ve Silme (Siyah)")
        cl = QVBoxLayout(cb)
        
        self.tool_mode = QComboBox()
        self.tool_mode.addItems(["Sadece İzleme Modu", "Kırpma Modu (Dikdörtgen Çiz)", "Silgi Modu (Siyah Fırça)"])
        self.tool_mode.currentIndexChanged.connect(self._tool_mode_changed)
        
        self.erase_size_row, self.erase_size = make_slider_row("Silgi Kalınlığı:", 1, 200, 20)
        
        cl.addWidget(QLabel("Etkileşim Modu:"))
        cl.addWidget(self.tool_mode)
        
        lbl_info = QLabel("Kırpma: Görüntü üzerinde sol tuşa basılı tutarak alan seçin.\nSilgi: Siyah renkle lekeleri temizlemek için boyayın.")
        lbl_info.setWordWrap(True)
        lbl_info.setStyleSheet("color: #8b949e; margin-top:10px;")
        cl.addWidget(lbl_info)
        cl.addWidget(self.erase_size_row)
        
        btn_reset_tool = QPushButton("🛠  Araç Modundan Çık")
        btn_reset_tool.clicked.connect(lambda: self.tool_mode.setCurrentIndex(0))
        cl.addWidget(btn_reset_tool)
        
        vl.addWidget(cb)
        vl.addStretch()
        return w

    def _tool_mode_changed(self):
        idx = self.tool_mode.currentIndex()
        modes = ["view", "crop", "erase"]
        self.viewer_proc.label.mode = modes[idx]

    def _apply_interactive_crop(self, x, y, w, h):
        if self.working_img is None: return
        h_orig, w_orig = self.working_img.shape[:2]
        x_max, y_max = min(x+w, w_orig), min(y+h, h_orig)
        x_min, y_min = max(0, x), max(0, y)
        if (x_max - x_min) > 0 and (y_max - y_min) > 0:
            self.history.append(self.working_img.copy())
            self.working_img = self.working_img[y_min:y_max, x_min:x_max]
            self._refresh_views()
            self.status_lbl.setText(f"✔ Görüntü kırpıldı: {w}x{h}")
            self.tool_mode.setCurrentIndex(0)

    def _apply_interactive_erase(self, x, y, is_drawing):
        if self.working_img is None: return
        import cv2
        if not self._is_erasing:
            self.history.append(self.working_img.copy())
            self._is_erasing = True
        
        b = self.erase_size.value()
        color = (0,0,0) if self.working_img.ndim==3 else 0
        cv2.circle(self.working_img, (x, y), b, color, -1)
        self.viewer_proc.set_image(self.working_img, self.zoom)

    def _erase_done(self):
        self._is_erasing = False
        self._refresh_views()
        self.status_lbl.setText("✔ Silme / Boyama uygulandı")

    def _tab_camera(self):
        w = QWidget()
        vl = QVBoxLayout(w)
        
        cb = QGroupBox("🚀 Profesyonel Segmentasyon & Görünmezlik")
        cl = QVBoxLayout(cb)
        
        self.btn_cam_toggle = QPushButton("1. Kamerayı Başlat (Odayı Anında Kaydet)")
        self.btn_cam_toggle.setStyleSheet("background-color: #004d40; color: white; padding: 15px; font-weight: bold; font-size: 14px;")
        self.btn_cam_toggle.clicked.connect(self._toggle_camera)
        
        self.btn_cloak_toggle = QPushButton("✨ 2. MONTU GÖSTER (OTOMATİK ALGILAR) ✨")
        self.btn_cloak_toggle.setCheckable(True)
        self.btn_cloak_toggle.clicked.connect(self._activate_color_picker)
        self.btn_cloak_toggle.setEnabled(False)
        self.btn_cloak_toggle.setStyleSheet("font-size: 14px; padding: 15px; background-color: #512da8; color: white; font-weight: bold; border-radius: 8px;")
        
        # --- SEGMENTASYON PARAMETRELERİ ---
        self.seg_sens_row, self.seg_sens = make_slider_row("🔬 Segment Çözünürlüğü (Delta):", 5, 150, 45)
        self.kernel_blur_row, self.kernel_blur = make_slider_row("🌀 Kernel Düzgünleştirme (Blur):", 1, 51, 21, step=2)
        
        self.cloak_tol_row, self.cloak_tol = make_slider_row("🎨 RGB Renk Ağırlığı:", 5, 120, 60)
        self.cloak_tol.valueChanged.connect(self._update_hsv_bounds)
        
        # --- MORFOLOJİK KONTROLLER ---
        self.morph_erode_row, self.morph_erode = make_slider_row("Aşındırma (Kernel-Erosion):", 0, 20, 5)
        self.morph_dilate_row, self.morph_dilate = make_slider_row("Genişletme (Kernel-Dilation):", 0, 30, 10)

        cl.addWidget(self.btn_cam_toggle)
        
        info = QLabel("Segmentasyon Mantığı:\\nSistem, renklerden ziyade 'Neyin değiştiğine' (Segmentasyona) odaklanır. Kameradaki 'Kernel' algoritmaları sayesinde piksel kaymaları en aza indirilir.")
        info.setWordWrap(True)
        info.setStyleSheet("color: #b0bec5; margin: 10px 0; font-size: 11px;")
        
        cl.addWidget(self.btn_cloak_toggle)
        cl.addWidget(info)
        cl.addWidget(self.seg_sens_row)
        cl.addWidget(self.kernel_blur_row)
        cl.addWidget(self.cloak_tol_row)
        
        ml = QGroupBox("🧪 Kernel & Morfoloji Laboratuvarı")
        ml.setStyleSheet("border: 1px solid #333; margin-top: 10px; padding: 15px;")
        mvl = QVBoxLayout(ml)
        mvl.addWidget(self.morph_erode_row)
        mvl.addWidget(self.morph_dilate_row)
        cl.addWidget(ml)
        
        # Compatiblity dummy vars
        self.btn_bg_capture = QPushButton()
        self.btn_pick_color = QPushButton()
        self.cloak_erode = self.morph_erode # Alias
        self.cloak_dilate = self.morph_dilate # Alias
        self.cloak_open = QSlider() # Dummy
        self.cloak_close = QSlider() # Dummy
        
        vl.addWidget(cb)
        vl.addStretch()
        return w

    def _toggle_camera(self):
        if self.camera_timer.isActive():
            self.camera_timer.stop()
            if hasattr(self, 'countdown_timer'): self.countdown_timer.stop()
            if self.cap:
                self.cap.release()
                self.cap = None
            self.btn_cam_toggle.setText("1. Kamerayı Başlat")
            self.btn_cam_toggle.setStyleSheet("background-color: #004d40; color: white; padding: 15px; font-weight: bold; font-size: 14px;")
            self.btn_cloak_toggle.setEnabled(False)
            self.btn_cloak_toggle.setChecked(False)
            self.cloak_bg = None
            self.status_lbl.setText("Kamera kapatıldı.")
        else:
            if self.cap is None:
                self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                QMessageBox.critical(self, "Hata", "Kamera açılamadı! Lütfen izinleri kontrol edin.")
                return
            
            # ANINDA ARKA PLAN KAYDET:
            for _ in range(15):
                self.cap.read()
            ret, frame = self.cap.read()
            if ret:
                self.cloak_bg = cv2.flip(frame, 1)

            self.btn_cam_toggle.setText("Kamerayı Kapat")
            self.btn_cam_toggle.setStyleSheet("background-color: #b71c1c; color: white; padding: 15px; font-weight: bold; font-size: 14px;")
            self.camera_timer.start(30)
            self.btn_cloak_toggle.setEnabled(True)
            self.btn_bg_capture.setEnabled(False)
            self.status_lbl.setText("✔ Arka plan anında kopyalandı. Montunuzu hedef kareye tutup Sihri Başlatın!")

    def _countdown_tick(self):
        self.countdown_val -= 1
        if self.countdown_val > 0:
            self.status_lbl.setText(f"Lütfen Kameradan ÇEKİLİN! Odanız kopyalanıyor... {self.countdown_val}")
        else:
            self.countdown_timer.stop()
            self._capture_bg()

    def _capture_bg(self):
        import cv2
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self.cloak_bg = cv2.flip(frame, 1)
                self.btn_cloak_toggle.setEnabled(True)
                self.status_lbl.setText("✔ Odanızın arka planı KOPYALANDI. Şimdi geçip montunuzu yeşil hedefe tutun ve Sihri Başlatın!")

    def _activate_color_picker(self):
        if not self.btn_cloak_toggle.isChecked():
            self.status_lbl.setText("Görünmezlik pelerini çıkarıldı.")
            return

        if not self.cap or not self.cap.isOpened(): return
        ret, frame_cap = self.cap.read()
        if not ret: return
        frame = cv2.flip(frame_cap, 1)
        
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        
        roi = frame[cy-40:cy+40, cx-40:cx+40]
        avg_color = cv2.mean(roi)[:3] # B, G, R
        bgr_pixel = np.uint8([[[int(avg_color[0]), int(avg_color[1]), int(avg_color[2])]]])
        hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0][0]
        
        self.picked_hsv = hsv_pixel
        self._update_hsv_bounds()
        
        b, g, r = int(avg_color[0]), int(avg_color[1]), int(avg_color[2])
        self.status_lbl.setText(f"✨ SİHİR AKTİF! RGB Formatı Analiz Edildi: Kırmızı({r}) Yeşil({g}) Mavi({b}). Mont görünmez yapıldı!")

    def _color_picked(self, x, y, pos_list):
        if not self.camera_timer.isActive():
            if self.working_img is None: return
            frame = self.working_img.copy()
        else:
            ret, frame_cap = self.cap.read()
            if not ret: return
            frame = cv2.flip(frame_cap, 1)

        h, w = frame.shape[:2]
        x, y = min(max(x, 0), w-1), min(max(y, 0), h-1)
        
        # Seçilen tıklamanın olduğu alandaki küçük çevrenin renk ortalamasını al
        roi = frame[max(0, y-2):min(h, y+3), max(0, x-2):min(w, x+3)]
        if roi.size == 0: return

        avg_color = cv2.mean(roi)[:3] # B, G, R
        bgr_pixel = np.uint8([[[avg_color[0], avg_color[1], avg_color[2]]]])
        hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0][0]
        
        self.picked_hsv = hsv_pixel
        self._update_hsv_bounds()
        
        self.viewer_proc.label.mode = "view"
        self.btn_cloak_toggle.setEnabled(True)
        self.status_lbl.setText(f"🎨 Renk tanındı! Hue/Tint = {self.picked_hsv[0]}. ✨ Sihri (4. Adım) başlatabilirsiniz!")

    def _update_hsv_bounds(self):
        if not hasattr(self, 'picked_hsv') or self.picked_hsv is None: return
        tol = self.cloak_tol.value()
        h_val = int(self.picked_hsv[0])
        s_val = int(self.picked_hsv[1])
        v_val = int(self.picked_hsv[2])
        
        # OpenCV Hue limit 0-179
        lower_h = max(0, h_val - min(tol//2 + 5, h_val))
        upper_h = min(179, h_val + tol//2 + 5)
        
        self.cloak_hsv_lower = np.array([lower_h, max(2, s_val - tol), max(2, v_val - tol * 2)], dtype=np.uint8)
        self.cloak_hsv_upper = np.array([upper_h, min(255, s_val + tol), min(255, v_val + tol * 2)], dtype=np.uint8)

    def _update_camera_frame(self):
        import cv2
        import numpy as np
        if not self.cap or not self.cap.isOpened(): return
        ret, frame = self.cap.read()
        if not ret: return
        
        frame = cv2.flip(frame, 1)
        
        # Target rectangle
        if self.btn_cloak_toggle.isEnabled() and not self.btn_cloak_toggle.isChecked():
            h, w = frame.shape[:2]
            cx, cy = w // 2, h // 2
            cv2.rectangle(frame, (cx-40, cy-40), (cx+40, cy+40), (0, 255, 0), 2)
            cv2.putText(frame, "MONTU BURAYA TUTUN", (cx-90, cy-50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # --- ŞİMŞEK SENSÖR (0.3sn) ---
            roi = frame[cy-40:cy+40, cx-40:cx+40]
            avg_bgr = cv2.mean(roi)[:3]
            if self.prev_avg_color is not None:
                dist = np.linalg.norm(np.array(avg_bgr) - np.array(self.prev_avg_color))
                if dist < 6: # Hassasiyet arttırıldı
                    self.stable_counter += 1
                else:
                    self.stable_counter = 0
                
                # Görsel Dolum Çubuğu
                progress = min(100, int((self.stable_counter / 10.0) * 100))
                if progress > 5:
                    cv2.rectangle(frame, (cx-40, cy+42), (cx-40 + int(0.8 * progress), cy+48), (0, 255, 0), -1)
                    cv2.putText(frame, f"ALGILANIYOR %{progress}", (cx-45, cy+60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

                if self.stable_counter >= 10:
                    self.btn_cloak_toggle.setChecked(True)
                    self._activate_color_picker()
                    self.stable_counter = 0
                    # En iyi segmentasyon ayarlarını otomatik oturt
                    self.kernel_blur.setValue(25)
                    self.morph_dilate.setValue(12)
            self.prev_avg_color = avg_bgr

        if self.btn_cloak_toggle.isChecked() and self.cloak_bg is not None and self.cloak_hsv_lower is not None:
            # --- PROFESYONEL SEGMENTASYON HATTİ ---
            
            # 1. Kernel Smoothening (Noise removal)
            k_blur = self.kernel_blur.value()
            if k_blur % 2 == 0: k_blur += 1
            smooth_frame = cv2.GaussianBlur(frame, (k_blur, k_blur), 0)
            
            # 2. Arka Plan Segmentasyonu (Absolute Difference)
            diff = cv2.absdiff(frame, self.cloak_bg)
            gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            _, mask_seg = cv2.threshold(gray_diff, self.seg_sens.value(), 255, cv2.THRESH_BINARY)
            
            # 3. Renk Segmentasyonu (HSV)
            hsv = cv2.cvtColor(smooth_frame, cv2.COLOR_BGR2HSV)
            mask_hsv = cv2.inRange(hsv, self.cloak_hsv_lower, self.cloak_hsv_upper)
            
            # 4. HİBRİT KERNEL BİRLEŞTİRME
            # Hem hareket/farklılık hem de renk uyuyorsa pelerindir
            mask = cv2.bitwise_and(mask_seg, mask_hsv)
            
            # 5. Morfolojik Kernel Operasyonları
            er = self.morph_erode.value()
            di = self.morph_dilate.value()
            if er > 0: mask = cv2.erode(mask, np.ones((er*2+1, er*2+1), np.uint8))
            if di > 0: mask = cv2.dilate(mask, np.ones((di*2+1, di*2+1), np.uint8))
            
            # 6. Kenar Yumuşatma (Advanced Kernel Blending)
            mask_soft = cv2.GaussianBlur(mask, (31, 31), 0)
            alpha = mask_soft.astype(float) / 255.0
            alpha_bgr = cv2.merge([alpha, alpha, alpha])
            
            # Final Rendering
            bg_float, fg_float = self.cloak_bg.astype(float), frame.astype(float)
            final = (alpha_bgr * bg_float) + ((1.0 - alpha_bgr) * fg_float)
            self.working_img = final.astype(np.uint8)
        else:
            self.working_img = frame
            
        self.viewer_proc.set_image(self.working_img, self.zoom)


    def _apply_btn(self, fn):
        btn = QPushButton("▶  Uygula")
        btn.setObjectName("btnApply")
        btn.clicked.connect(fn)
        return btn

    # ── Bulanıklaştırma ────────────────────────────────────────────────────────
    def _tab_blur(self):
        w = QWidget()
        vl = QVBoxLayout(w)

        # Gaussian
        gb = QGroupBox("Gaussian Blur")
        gl = QVBoxLayout(gb)
        self.g_ksize_row, self.g_ksize = make_slider_row("Kernel Boyutu:", 1, 51, 5)
        self.g_sigma_row, self.g_sigma = make_slider_row("Sigma (σ):", 0.0, 10.0, 0.0, double=True)
        gl.addWidget(self.g_ksize_row)
        gl.addWidget(self.g_sigma_row)
        gl.addWidget(self._apply_btn(self._apply_gaussian))
        vl.addWidget(gb)

        # Gaussian Grafik (canlı)
        gauss_graph_box = QGroupBox("📈  Gaussian Çekirdeği (Canlı Grafik)")
        gg_layout = QVBoxLayout(gauss_graph_box)
        self.gauss_graph = GaussianGraphWidget()
        gg_layout.addWidget(self.gauss_graph)
        vl.addWidget(gauss_graph_box)

        # Slider değişince grafik güncellensin
        self.g_ksize.valueChanged.connect(self._update_gauss_graph)
        self.g_sigma.valueChanged.connect(self._update_gauss_graph)

        # Median
        mb = QGroupBox("Median Filtre")
        ml = QVBoxLayout(mb)
        self.med_ksize_row, self.med_ksize = make_slider_row("Kernel Boyutu:", 1, 31, 3)
        ml.addWidget(self.med_ksize_row)
        ml.addWidget(self._apply_btn(self._apply_median))
        vl.addWidget(mb)

        # Box Blur
        bb = QGroupBox("Box Blur")
        bl = QVBoxLayout(bb)
        self.box_ksize_row, self.box_ksize = make_slider_row("Kernel Boyutu:", 1, 51, 5)
        bl.addWidget(self.box_ksize_row)
        bl.addWidget(self._apply_btn(self._apply_box))
        vl.addWidget(bb)

        # Bilateral
        bif = QGroupBox("Bilateral Filtre (Kenar Koruma)")
        bifl = QVBoxLayout(bif)
        self.bil_d_row, self.bil_d = make_slider_row("Çap (d):", 1, 25, 9)
        self.bil_sc_row, self.bil_sc = make_slider_row("Renk Sigma:", 1, 150, 75)
        self.bil_ss_row, self.bil_ss = make_slider_row("Uzay Sigma:", 1, 150, 75)
        bifl.addWidget(self.bil_d_row)
        bifl.addWidget(self.bil_sc_row)
        bifl.addWidget(self.bil_ss_row)
        bifl.addWidget(self._apply_btn(self._apply_bilateral))
        vl.addWidget(bif)

        vl.addStretch()
        return w

    # ── İyileştirme ────────────────────────────────────────────────────────────
    def _tab_enhance(self):
        w = QWidget()
        vl = QVBoxLayout(w)

        hb = QGroupBox("Histogram Eşitleme")
        hl = QVBoxLayout(hb)
        hl.addWidget(QLabel("Kontrastı otomatik iyileştirir."))
        hl.addWidget(self._apply_btn(self._apply_hist_eq))
        vl.addWidget(hb)

        cb = QGroupBox("CLAHE (Uyarlamalı)")
        cl = QVBoxLayout(cb)
        self.clahe_clip_row, self.clahe_clip = make_slider_row("Clip Limit:", 1.0, 40.0, 2.0, double=True)
        self.clahe_tile_row, self.clahe_tile = make_slider_row("Tile Boyutu:", 1, 16, 8)
        cl.addWidget(self.clahe_clip_row)
        cl.addWidget(self.clahe_tile_row)
        cl.addWidget(self._apply_btn(self._apply_clahe))
        vl.addWidget(cb)

        # Brightness / Contrast
        bc = QGroupBox("Parlaklık & Kontrast")
        bcl = QVBoxLayout(bc)
        self.bright_row, self.bright_sl = make_slider_row("Parlaklık:", -100, 100, 0)
        self.contr_row, self.contr_sl = make_slider_row("Kontrast (α×10):", 1, 30, 10)
        bcl.addWidget(self.bright_row)
        bcl.addWidget(self.contr_row)
        bcl.addWidget(self._apply_btn(self._apply_brightness))
        vl.addWidget(bc)

        vl.addStretch()
        return w

    # ── Kenar Tespiti ──────────────────────────────────────────────────────────
    def _tab_edge(self):
        w = QWidget()
        vl = QVBoxLayout(w)

        # Sobel
        sb = QGroupBox("Sobel")
        sl = QVBoxLayout(sb)
        self.sobel_axis = QComboBox()
        self.sobel_axis.addItems(["XY (Birleşik)", "X (Yatay)", "Y (Dikey)"])
        self.sobel_ksize_row, self.sobel_ksize = make_slider_row("Kernel:", 1, 7, 3)
        sl.addWidget(QLabel("Eksen:")); sl.addWidget(self.sobel_axis)
        sl.addWidget(self.sobel_ksize_row)
        sl.addWidget(self._apply_btn(self._apply_sobel))
        vl.addWidget(sb)

        # Canny
        canb = QGroupBox("Canny")
        canl = QVBoxLayout(canb)
        self.canny_t1_row, self.canny_t1 = make_slider_row("Eşik 1:", 0, 255, 50)
        self.canny_t2_row, self.canny_t2 = make_slider_row("Eşik 2:", 0, 255, 150)
        canl.addWidget(self.canny_t1_row)
        canl.addWidget(self.canny_t2_row)
        canl.addWidget(self._apply_btn(self._apply_canny))
        vl.addWidget(canb)

        # Laplacian
        lapb = QGroupBox("Laplacian")
        lapl = QVBoxLayout(lapb)
        self.lap_ksize_row, self.lap_ksize = make_slider_row("Kernel:", 1, 9, 3)
        lapl.addWidget(self.lap_ksize_row)
        lapl.addWidget(self._apply_btn(self._apply_laplacian))
        vl.addWidget(lapb)

        vl.addStretch()
        return w

    # ── Morfoloji ──────────────────────────────────────────────────────────────
    def _tab_morph(self):
        w = QWidget()
        vl = QVBoxLayout(w)
        mb = QGroupBox("Morfolojik İşlem")
        ml = QVBoxLayout(mb)

        self.morph_op = QComboBox()
        self.morph_op.addItems(["Erozyon", "Genişleme", "Açma", "Kapama", "Gradyan", "Üst Şapka", "Siyah Şapka"])
        self.morph_shape = QComboBox()
        self.morph_shape.addItems(["Dikdörtgen", "Elips", "Çapraz"])
        self.morph_ksize_row, self.morph_ksize = make_slider_row("Kernel:", 1, 31, 3)
        self.morph_iter_row, self.morph_iter = make_slider_row("Tekrar:", 1, 10, 1)

        ml.addWidget(QLabel("İşlem:")); ml.addWidget(self.morph_op)
        ml.addWidget(QLabel("Kernel Şekli:")); ml.addWidget(self.morph_shape)
        ml.addWidget(self.morph_ksize_row)
        ml.addWidget(self.morph_iter_row)
        ml.addWidget(self._apply_btn(self._apply_morph))
        vl.addWidget(mb)
        vl.addStretch()
        return w

    # ── Eşikleme ───────────────────────────────────────────────────────────────
    def _tab_thresh(self):
        w = QWidget()
        vl = QVBoxLayout(w)
        tb = QGroupBox("Eşikleme")
        tl = QVBoxLayout(tb)

        self.thresh_method = QComboBox()
        self.thresh_method.addItems(["Binary", "Binary Inv", "Otsu", "Adaptive Mean", "Adaptive Gaussian"])
        self.thresh_val_row, self.thresh_val = make_slider_row("Eşik Değeri:", 0, 255, 127)
        self.thresh_max_row, self.thresh_max = make_slider_row("Max Değer:", 0, 255, 255)
        self.thresh_block_row, self.thresh_block = make_slider_row("Blok Boyutu:", 3, 99, 11)
        self.thresh_c_row, self.thresh_c = make_slider_row("C Değeri:", -20, 20, 2)

        tl.addWidget(QLabel("Yöntem:")); tl.addWidget(self.thresh_method)
        tl.addWidget(self.thresh_val_row)
        tl.addWidget(self.thresh_max_row)
        tl.addWidget(self.thresh_block_row)
        tl.addWidget(self.thresh_c_row)
        tl.addWidget(self._apply_btn(self._apply_thresh))
        vl.addWidget(tb)
        vl.addStretch()
        return w

    # ── Geometrik ──────────────────────────────────────────────────────────────
    def _tab_geom(self):
        w = QWidget()
        vl = QVBoxLayout(w)

        # Döndürme
        rb = QGroupBox("Döndürme")
        rl = QVBoxLayout(rb)
        self.rot_angle_row, self.rot_angle = make_slider_row("Açı (°):", -180, 180, 0)
        rl.addWidget(self.rot_angle_row)
        rl.addWidget(self._apply_btn(self._apply_rotate))
        vl.addWidget(rb)

        # Ölçekleme
        scb = QGroupBox("Ölçekleme")
        scl = QVBoxLayout(scb)
        self.scale_fx_row, self.scale_fx = make_slider_row("FX:", 1, 50, 10, double=True)
        self.scale_fy_row, self.scale_fy = make_slider_row("FY:", 1, 50, 10, double=True)
        scl.addWidget(self.scale_fx_row)
        scl.addWidget(self.scale_fy_row)
        scl.addWidget(self._apply_btn(self._apply_scale))
        vl.addWidget(scb)

        # Çevirme
        flb = QGroupBox("Yansıtma (Flip)")
        fll = QVBoxLayout(flb)
        self.flip_mode = QComboBox()
        self.flip_mode.addItems(["Yatay", "Dikey", "Her İkisi"])
        fll.addWidget(self.flip_mode)
        fll.addWidget(self._apply_btn(self._apply_flip))
        vl.addWidget(flb)

        # Kuantalama
        qb = QGroupBox("Bit Kuantalama (Bit Depth)")
        ql = QVBoxLayout(qb)
        self.quant_bits_row, self.quant_bits = make_slider_row("Bit Derinliği:", 1, 8, 8)
        ql.addWidget(self.quant_bits_row)
        ql.addWidget(self._apply_btn(self._apply_quantize))
        vl.addWidget(qb)

        vl.addStretch()
        return w

    # ── Renk ───────────────────────────────────────────────────────────────────
    def _tab_color(self):
        w = QWidget()
        vl = QVBoxLayout(w)
        cb = QGroupBox("Renk Uzayı Dönüşümü")
        cl = QVBoxLayout(cb)
        self.color_mode = QComboBox()
        self.color_mode.addItems(["Orijinal", "Gri Ton", "HSV", "LAB"])
        cl.addWidget(self.color_mode)
        cl.addWidget(self._apply_btn(self._apply_color))
        vl.addWidget(cb)
        vl.addStretch()
        return w

    # ── Sağ panel ──────────────────────────────────────────────────────────────
    def _build_right_panel(self):
        panel = QWidget()
        vl = QVBoxLayout(panel)
        vl.setContentsMargins(4, 8, 8, 8)
        vl.setSpacing(10)

        hist_box = QGroupBox("📊  Histogram")
        hl = QVBoxLayout(hist_box)
        self.histogram = HistogramWidget()
        hl.addWidget(self.histogram)
        self.hist_target = QComboBox()
        self.hist_target.addItems(["İşlenmiş", "Orijinal"])
        self.hist_target.currentIndexChanged.connect(self._refresh_histogram)
        hl.addWidget(self.hist_target)
        vl.addWidget(hist_box)

        info_box = QGroupBox("ℹ️  Görüntü Bilgisi")
        il = QVBoxLayout(info_box)
        self.info_lbl = QLabel("Henüz görüntü yüklenmedi.")
        self.info_lbl.setWordWrap(True)
        self.info_lbl.setObjectName("infoLabel")
        il.addWidget(self.info_lbl)
        vl.addWidget(info_box)

        reset_box = QGroupBox("🔄  Hızlı İşlemler")
        rl = QVBoxLayout(reset_box)
        btn_reset_full = QPushButton("↺  Orijinale Dön")
        btn_reset_full.setObjectName("btnReset")
        btn_reset_full.clicked.connect(self._reset)
        btn_save2 = QPushButton("💾  Farklı Kaydet")
        btn_save2.setObjectName("btnSave")
        btn_save2.clicked.connect(self._save_file)
        rl.addWidget(btn_reset_full)
        rl.addWidget(btn_save2)
        vl.addWidget(reset_box)

        vl.addStretch()
        return panel

    # ── Tema ───────────────────────────────────────────────────────────────────
    def _apply_theme(self):
        self.setStyleSheet(DARK_QSS)

    # ── Dosya işlemleri ────────────────────────────────────────────────────────
    def _open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Görüntü Aç", str(Path.home()),
            "Görüntüler (*.jpg *.jpeg *.png *.bmp *.tiff *.tif)"
        )
        if path:
            self._load_image(path)

    def _load_image(self, path):
        # cv2.imread, Türkçe veya özel karakter olan yollarda "None" döndürür:
        # np.fromfile + cv2.imdecode bu sorunu çözer.
        img_array = np.fromfile(path, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR) if img_array.size > 0 else None
        if img is None:
            QMessageBox.critical(self, "Hata", f"Görüntü okunamadı:\n{path}")
            return
        self.original_img = img.copy()
        self.working_img = img.copy()
        self.history.clear()
        self._refresh_views()
        h, w = img.shape[:2]
        ch = img.shape[2] if img.ndim == 3 else 1
        self.info_lbl.setText(
            f"<b>Dosya:</b> {Path(path).name}<br>"
            f"<b>Boyut:</b> {w} × {h} px<br>"
            f"<b>Kanal:</b> {ch}<br>"
            f"<b>dtype:</b> {img.dtype}"
        )
        self.status_lbl.setText(f"Yüklendi: {Path(path).name}  ({w}×{h})")

    def _save_file(self):
        if self.working_img is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Görüntüyü Kaydet", "goruntu_islenmiş.png",
            "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)"
        )
        if path:
            ext = Path(path).suffix.lower()
            if not ext:
                ext = ".png"
                path += ext
            is_success, im_buf_arr = cv2.imencode(ext, self.working_img)
            if is_success:
                im_buf_arr.tofile(path)
                self.status_lbl.setText(f"Kaydedildi: {Path(path).name}")
            else:
                QMessageBox.critical(self, "Hata", f"Görüntü kaydedilemedi:\n{path}")

    def _reset(self):
        if self.original_img is None:
            return
        self.history.append(self.working_img.copy())
        self.working_img = self.original_img.copy()
        self._refresh_views()
        self.status_lbl.setText("Orijinale sıfırlandı.")

    def _undo(self):
        if self.history:
            self.working_img = self.history.pop()
            self._refresh_views()
            self.status_lbl.setText("Geri alındı.")

    # ── Görünüm güncelleme ─────────────────────────────────────────────────────
    def _refresh_views(self):
        if self.working_img is not None:
            self.viewer_proc.set_image(self.working_img, self.zoom)
        if self.original_img is not None:
            self.viewer_orig.set_image(self.original_img, self.zoom)
        self._refresh_histogram()
        self._update_psnr()

    def _refresh_histogram(self):
        target = self.working_img if self.hist_target.currentIndex() == 0 else self.original_img
        self.histogram.update_histogram(target)

    def _update_psnr(self):
        if self.original_img is not None and self.working_img is not None:
            try:
                o = cv2.cvtColor(self.original_img, cv2.COLOR_BGR2GRAY) if self.original_img.ndim == 3 else self.original_img
                p = cv2.cvtColor(self.working_img, cv2.COLOR_BGR2GRAY) if self.working_img.ndim == 3 else self.working_img
                if o.shape == p.shape:
                    psnr = FilterEngine.compute_psnr(o, p)
                    mse = np.mean((o.astype(float) - p.astype(float)) ** 2)
                    self.psnr_lbl.setText(f"PSNR: {psnr:.1f} dB  |  MSE: {mse:.1f}")
                else:
                    self.psnr_lbl.setText("")
            except Exception:
                self.psnr_lbl.setText("")

    def _apply_filter(self, result: np.ndarray, name: str):
        if result is None:
            return
        self.history.append(self.working_img.copy())
        self.working_img = result
        self._refresh_views()
        self.status_lbl.setText(f"✔  {name} uygulandı")

    def _set_zoom(self, z):
        self.zoom = max(0.1, min(5.0, z))
        self.zoom_label.setText(f"   🔍 Zoom: {int(self.zoom*100)}%")
        self._refresh_views()

    def _check_img(self):
        if self.working_img is None:
            QMessageBox.information(self, "Bilgi", "Önce bir görüntü açın.")
            return False
        return True

    # ── Filtre uygulamaları ────────────────────────────────────────────────────
    def _update_gauss_graph(self):
        k = self.g_ksize.value()
        s = self.g_sigma.value() / 10.0
        self.gauss_graph.update_graph(k, s)

    def _apply_gaussian(self):
        if not self._check_img(): return
        k = self.g_ksize.value()
        s = self.g_sigma.value() / 10.0
        self._apply_filter(FilterEngine.gaussian_blur(self.working_img, k, s), f"Gaussian Blur k={k|1} σ={s:.1f}")

    def _apply_median(self):
        if not self._check_img(): return
        k = self.med_ksize.value()
        self._apply_filter(FilterEngine.median_blur(self.working_img, k), f"Median Blur k={k|1}")

    def _apply_box(self):
        if not self._check_img(): return
        k = self.box_ksize.value()
        self._apply_filter(FilterEngine.box_blur(self.working_img, k), f"Box Blur k={k|1}")

    def _apply_bilateral(self):
        if not self._check_img(): return
        d = self.bil_d.value()
        sc = self.bil_sc.value()
        ss = self.bil_ss.value()
        self._apply_filter(FilterEngine.bilateral_filter(self.working_img, d, sc, ss), f"Bilateral d={d}")

    def _apply_hist_eq(self):
        if not self._check_img(): return
        self._apply_filter(FilterEngine.hist_equalize(self.working_img), "Histogram Eşitleme")

    def _apply_clahe(self):
        if not self._check_img(): return
        clip = self.clahe_clip.value() / 10.0
        tile = self.clahe_tile.value()
        self._apply_filter(FilterEngine.clahe(self.working_img, clip, tile), f"CLAHE clip={clip:.1f} tile={tile}")

    def _apply_brightness(self):
        if not self._check_img(): return
        b = self.bright_sl.value()
        a = self.contr_sl.value() / 10.0
        result = cv2.convertScaleAbs(self.working_img, alpha=a, beta=b)
        self._apply_filter(result, f"Parlaklık β={b} α={a:.1f}")

    def _apply_sobel(self):
        if not self._check_img(): return
        axes_map = {0: "xy", 1: "x", 2: "y"}
        axis = axes_map[self.sobel_axis.currentIndex()]
        k = self.sobel_ksize.value()
        self._apply_filter(FilterEngine.sobel_edge(self.working_img, axis, k | 1), f"Sobel {axis.upper()} k={k|1}")

    def _apply_canny(self):
        if not self._check_img(): return
        t1 = self.canny_t1.value()
        t2 = self.canny_t2.value()
        self._apply_filter(FilterEngine.canny_edge(self.working_img, t1, t2), f"Canny t1={t1} t2={t2}")

    def _apply_laplacian(self):
        if not self._check_img(): return
        k = self.lap_ksize.value()
        self._apply_filter(FilterEngine.laplacian_edge(self.working_img, k), f"Laplacian k={k|1}")

    def _apply_morph(self):
        if not self._check_img(): return
        op = self.morph_op.currentText()
        shape = self.morph_shape.currentText()
        k = self.morph_ksize.value()
        it = self.morph_iter.value()
        self._apply_filter(FilterEngine.morphology(self.working_img, op, shape, k, it), f"{op} k={k|1}×{it}")

    def _apply_thresh(self):
        if not self._check_img(): return
        method = self.thresh_method.currentText()
        tv = self.thresh_val.value()
        mv = self.thresh_max.value()
        bs = self.thresh_block.value()
        c = self.thresh_c.value()
        self._apply_filter(FilterEngine.threshold(self.working_img, method, tv, mv, bs, c), f"Eşikleme ({method})")

    def _apply_rotate(self):
        if not self._check_img(): return
        angle = self.rot_angle.value()
        self._apply_filter(FilterEngine.rotate(self.working_img, angle), f"Döndürme {angle}°")

    def _apply_scale(self):
        if not self._check_img(): return
        fx = self.scale_fx.value() / 10.0
        fy = self.scale_fy.value() / 10.0
        self._apply_filter(FilterEngine.scale_image(self.working_img, fx, fy), f"Ölçekleme fx={fx:.1f} fy={fy:.1f}")

    def _apply_flip(self):
        if not self._check_img(): return
        mode = self.flip_mode.currentText()
        self._apply_filter(FilterEngine.flip(self.working_img, mode), f"Flip {mode}")

    def _apply_color(self):
        if not self._check_img(): return
        mode = self.color_mode.currentText()
        if mode == "Orijinal":
            self._apply_filter(self.original_img.copy(), "Orijinal Renk")
            return
        self._apply_filter(FilterEngine.convert_color(self.working_img, mode), f"Renk: {mode}")

    def _apply_quantize(self):
        if not self._check_img(): return
        bits = self.quant_bits.value()
        self._apply_filter(FilterEngine.quantize(self.working_img, bits), f"Kuantalama {bits}-bit")


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
