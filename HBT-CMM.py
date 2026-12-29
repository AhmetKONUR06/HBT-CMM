import sys
import re
import csv
from pathlib import Path
import fitz
import numpy as np
import cv2
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QTableWidget, QTableWidgetItem,
    QGraphicsView, QGraphicsScene, QGraphicsRectItem, QGraphicsEllipseItem,
    QGraphicsTextItem, QSplitter, QHeaderView, QMessageBox, QLabel,
    QComboBox, QCheckBox, QSpinBox, QGraphicsItem
)
from PyQt6.QtGui import QPixmap, QImage, QPen, QBrush, QColor, QFont, QPainter
from PyQt6.QtCore import Qt, QRectF, QPointF

try:
    from rapidocr_onnxruntime import RapidOCR
    OCR_ENGINE = RapidOCR()
except Exception:
    OCR_ENGINE = None

GDT_TYPES = ["DIST", "DIA", "RAD", "ANG", "TP", "PERP", "PAR", "FLAT", "PROF", "CONC"]

def classify_gdt_symbol_cell(cell_gray: np.ndarray) -> str:
    """FCF kutusunun en soldaki sembol hücresini geometrik özelliklere göre sınıflandırır."""
    if cell_gray is None or cell_gray.size == 0:
        return "TP"
    h, w = cell_gray.shape[:2]
    if h < 6 or w < 6:
        return "TP"

    pad_y = max(2, int(h * 0.14))
    pad_x = max(2, int(w * 0.14))
    roi = cell_gray[pad_y:max(pad_y + 3, h - pad_y), pad_x:max(pad_x + 3, w - pad_x)]
    if roi.size == 0:
        return "TP"

    _, thresh = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    rh, rw = thresh.shape
    total_ink = np.count_nonzero(thresh)
    if total_ink == 0:
        return "TP"

    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    circularity_max = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        peri = cv2.arcLength(cnt, True)
        if peri > 0 and area > (rh * rw * 0.04):
            circ = 4 * np.pi * area / (peri * peri)
            if circ > circularity_max:
                circularity_max = circ

    row_proj = np.sum(thresh > 0, axis=1) / max(1, rw)
    col_proj = np.sum(thresh > 0, axis=0) / max(1, rh)

    max_col_fill = float(np.max(col_proj))

    # 1. Konum (TP): Ortada kesişen artı + daire
    center_patch = thresh[int(rh * 0.35):int(rh * 0.65), int(rw * 0.35):int(rw * 0.65)]
    center_fill = np.count_nonzero(center_patch) / max(1, center_patch.size)
    if circularity_max > 0.65 and center_fill > 0.25:
        return "TP"

    # 2. Diklik (PERP): Altta yatay taban çizgisi + ortada tek dikey çizgi
    bottom_fill = float(np.max(row_proj[int(rh * 0.65):])) if int(rh * 0.65) < rh else 0.0
    mid_col_fill = float(np.max(col_proj[int(rw * 0.3):int(rw * 0.7)])) if int(rw * 0.7) > int(rw * 0.3) else 0.0
    if bottom_fill > 0.55 and mid_col_fill > 0.55 and circularity_max < 0.55:
        return "PERP"

    # 3. Paralellik (PAR): İki eğik/dikey çizgi, altta ve üstte yatay taban yok
    top_fill = float(np.max(row_proj[:max(1, int(rh * 0.3))]))
    if bottom_fill < 0.45 and top_fill < 0.45 and max_col_fill > 0.35 and circularity_max < 0.5:
        return "PAR"

    # 4. Düzlük (FLAT) vs Yüzey Profili (PROF)
    if bottom_fill > 0.55 and top_fill > 0.45:
        return "FLAT"
    if bottom_fill > 0.50 and top_fill <= 0.45:
        return "PROF"

    return "TP"

def detect_diameter_symbol_left(img_gray: np.ndarray, box_x0: float, box_y0: float, box_y1: float) -> bool:
    """Sayı kutusunun hemen solundaki alanda çap (Ø) sembolü arar."""
    h, w = img_gray.shape[:2]
    y0 = max(0, int(box_y0 - 2))
    y1 = min(h, int(box_y1 + 2))
    x1 = max(0, int(box_x0))
    x0 = max(0, int(box_x0 - (y1 - y0) * 1.35))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return False

    roi = img_gray[y0:y1, x0:x1]
    _, thresh = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        peri = cv2.arcLength(cnt, True)
        if peri > 0 and area > 12:
            circ = 4 * np.pi * area / (peri * peri)
            if circ > 0.62:
                return True
    return False

def parse_dimension_block(raw_text: str, force_dia: bool = False):
    """Ana ölçü bloğunu (Nominal, +Tol, -Tol, Tip) PC-DMIS kurallarına göre ayrıştırır."""
    clean = " ".join(raw_text.split())
    m_type = "DIA" if force_dia else "DIST"
    nominal = ""
    plus_tol = ""
    minus_tol = ""

    # Adet ön eklerini (8X, 3X vb.) nominal değerden ayır
    work = re.sub(r"^\s*\d+\s*[xX×]\s*", "", clean)
    up = work.upper()

    if "Ø" in work or "⌀" in work or "DIA" in up or force_dia:
        m_type = "DIA"
    elif re.match(r"^R\s*\d", up):
        m_type = "RAD"
    elif "°" in work:
        m_type = "ANG"

    num_str = re.sub(r"^[Ø⌀Rr\s]+", "", work)

    # 1. Simetrik ± tolerans
    pm = re.search(r"(\d+(?:[.,]\d+)?)\s*[±]\s*(\d+(?:[.,]\d+)?)", num_str)
    if pm:
        nominal = pm.group(1).replace(",", ".")
        plus_tol = pm.group(2).replace(",", ".")
        minus_tol = pm.group(2).replace(",", ".")
        return clean, m_type, nominal, plus_tol, minus_tol

    # 2. İki toleranslı yapı (PC-DMIS çift artı / çift eksi kuralları dahil)
    asym = re.search(
        r"(\d+(?:[.,]\d+)?)\s*([+-]?\s*\d+(?:[.,]\d+)?)\s+([+-]?\s*\d+(?:[.,]\d+)?)",
        num_str
    )
    if asym:
        nominal = asym.group(1).replace(",", ".")
        t1_raw = asym.group(2).replace(" ", "").replace(",", ".")
        t2_raw = asym.group(3).replace(" ", "").replace(",", ".")
        try:
            v1 = float(t1_raw)
            v2 = float(t2_raw)
            hi = max(v1, v2)
            lo = min(v1, v2)
            plus_tol = f"{hi:g}"
            minus_tol = f"{(-lo):g}" if lo != 0 else "0"
            return clean, m_type, nominal, plus_tol, minus_tol
        except ValueError:
            pass

    # 3. Tek sayı
    single = re.search(r"(\d+(?:[.,]\d+)?)", num_str)
    if single:
        nominal = single.group(1).replace(",", ".")

    return clean, m_type, nominal, plus_tol, minus_tol

def parse_fcf_block(raw_text: str, detected_symbol: str):
    """GD&T kontrol çerçevesi metnini ayrıştırır; datum sırasını soldan sağa korur."""
    clean = " ".join(raw_text.split())
    m_type = detected_symbol if detected_symbol in GDT_TYPES else "TP"
    nominal = "0"
    plus_tol = ""
    minus_tol = "0"
    datum = ""

    tol_match = re.search(r"[Ø⌀]?\s*(0[.,]\d+|\d+[.,]\d+)", clean)
    if tol_match:
        plus_tol = tol_match.group(1).replace(",", ".")

    tokens = re.findall(r"\b([A-Z])\b", clean.upper())
    datum_list = []
    for tok in tokens:
        if tok not in ("M", "L", "S", "P", "R", "U") and tok not in datum_list:
            datum_list.append(tok)
    if datum_list:
        datum = "-".join(datum_list)

    return clean, m_type, nominal, plus_tol, minus_tol, datum

class BalloonItem(QGraphicsEllipseItem):
    """Mouse ile sürüklenebilir kırmızı balon nesnesi."""
    def __init__(self, balloon_dict: dict, radius: float, parent_app):
        super().__init__(-radius, -radius, radius * 2, radius * 2)
        self.balloon_dict = balloon_dict
        self.parent_app = parent_app
        self.setPos(balloon_dict["cx"], balloon_dict["cy"])
        self.setBrush(QBrush(QColor(220, 0, 0)))
        self.setPen(QPen(QColor(255, 255, 255), 2))
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
            QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self.label = QGraphicsTextItem(str(balloon_dict["num"]), self)
        self.label.setDefaultTextColor(QColor(255, 255, 255))
        font_size = max(7, int(radius * 0.62))
        self.label.setFont(QFont("Arial", font_size, QFont.Weight.Bold))
        t_rect = self.label.boundingRect()
        self.label.setPos(-t_rect.width() / 2, -t_rect.height() / 2)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            pos = value
            self.balloon_dict["cx"] = pos.x()
            self.balloon_dict["cy"] = pos.y()
        return super().itemChange(change, value)

class DrawingGraphicsView(QGraphicsView):
    def __init__(self, parent_app):
        super().__init__()
        self.parent_app = parent_app
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.drawing_box = False
        self.panning = False
        self.start_point = QPointF()
        self.pan_start = QPointF()
        self.current_rect_item = None

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else (1 / 1.15)
        self.scale(factor, factor)

    def mousePressEvent(self, event):
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self.panning = True
            self.pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self.parent_app.pdf_doc is not None:
            clicked_item = self.itemAt(event.pos())
            if isinstance(clicked_item, (BalloonItem, QGraphicsTextItem)):
                super().mousePressEvent(event)
                return

            self.drawing_box = True
            self.start_point = self.mapToScene(event.pos())
            self.current_rect_item = QGraphicsRectItem(QRectF(self.start_point, self.start_point))
            self.current_rect_item.setPen(QPen(QColor(220, 0, 0), 2, Qt.PenStyle.DashLine))
            self.scene.addItem(self.current_rect_item)
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.panning:
            delta = event.position() - self.pan_start
            self.pan_start = event.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - delta.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - delta.y()))
            event.accept()
            return

        if self.drawing_box and self.current_rect_item is not None:
            rect = QRectF(self.start_point, self.mapToScene(event.pos())).normalized()
            self.current_rect_item.setRect(rect)
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.panning and event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self.panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return

        if self.drawing_box and event.button() == Qt.MouseButton.LeftButton:
            self.drawing_box = False
            if self.current_rect_item is not None:
                rect = self.current_rect_item.rect()
                self.scene.removeItem(self.current_rect_item)
                self.current_rect_item = None
                if rect.width() > 8 and rect.height() > 8:
                    self.parent_app.add_balloon_from_rect(rect)
            event.accept()
            return

        super().mouseReleaseEvent(event)

class HBTCMMApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HBT-CMM v4.0 | Teknik Resim Balonlama & PC-DMIS Metroloji İstasyonu")
        self.resize(1480, 900)
        self.pdf_doc = None
        self.pdf_path = ""
        self.current_page_idx = 0
        self.dpi = 250
        self.scale_factor = self.dpi / 72.0
        self.page_pixmap = None
        self.balloons_by_page = {}
        self.balloon_radius = 15
        self.init_ui()
        self.open_pdf()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(6, 4, 6, 6)
        main_layout.setSpacing(4)

        top_bar = QWidget()
        top_bar.setFixedHeight(42)
        toolbar = QHBoxLayout(top_bar)
        toolbar.setContentsMargins(2, 2, 2, 2)
        toolbar.setSpacing(6)

        btn_open = QPushButton("PDF Yükle")
        btn_open.clicked.connect(self.open_pdf)

        self.page_combo = QComboBox()
        self.page_combo.currentIndexChanged.connect(self.change_page)

        btn_undo = QPushButton("Son Balonu Sil")
        btn_undo.clicked.connect(self.delete_last_balloon)

        btn_del_sel = QPushButton("Seçili Satırı Sil")
        btn_del_sel.clicked.connect(self.delete_selected_row)

        lbl_size = QLabel("Balon Boyutu:")
        self.size_spin = QSpinBox()
        self.size_spin.setRange(8, 36)
        self.size_spin.setValue(self.balloon_radius)
        self.size_spin.valueChanged.connect(self.change_balloon_size)

        self.chk_box = QCheckBox("Seçim Çerçevesini Göster")
        self.chk_box.setChecked(True)
        self.chk_box.stateChanged.connect(self.redraw_scene)

        btn_csv = QPushButton("CSV İndir")
        btn_csv.setStyleSheet("background-color: #1e7e34; color: white; font-weight: bold; padding: 5px 12px;")
        btn_csv.clicked.connect(self.export_csv)

        btn_pdf = QPushButton("Balonlanmış PDF Kaydet")
        btn_pdf.setStyleSheet("background-color: #c82333; color: white; font-weight: bold; padding: 5px 12px;")
        btn_pdf.clicked.connect(self.export_pdf)

        info_lbl = QLabel("Sol Tık Sürükle: Balonla | Balona Basılı Tut: Taşı | Tekerlek: Zoom | Sağ/Orta Tık: Kaydır")
        info_lbl.setStyleSheet("color: #aaaaaa; font-size: 11px;")

        for w in (
            btn_open, QLabel("Sayfa:"), self.page_combo, btn_undo, btn_del_sel,
            lbl_size, self.size_spin, self.chk_box, btn_csv, btn_pdf, info_lbl
        ):
            toolbar.addWidget(w)
        toolbar.addStretch()
        main_layout.addWidget(top_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.view = DrawingGraphicsView(self)
        splitter.addWidget(self.view)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)

        lbl_table = QLabel("Balonlanan Ölçüler (Tip açılır listeden seçilebilir, hücreler çift tıklanarak düzenlenebilir)")
        lbl_table.setStyleSheet("font-weight: bold; padding: 2px;")
        right_layout.addWidget(lbl_table)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Balon", "Sayfa", "Ham Metin", "Tip", "Nominal", "+Tol", "-Tol", "Datum"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setDefaultSectionSize(28)
        for col, width in enumerate([58, 46, 145, 76, 72, 65, 65]):
            self.table.setColumnWidth(col, width)

        right_layout.addWidget(self.table)
        splitter.addWidget(right_panel)
        splitter.setSizes([930, 550])
        main_layout.addWidget(splitter, 1)

    def change_balloon_size(self, val):
        self.balloon_radius = val
        self.redraw_scene()

    def open_pdf(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Teknik Resim PDF Seçin", "", "PDF Dosyaları (*.pdf)")
        if not file_path:
            return
        try:
            self.pdf_doc = fitz.open(file_path)
            self.pdf_path = file_path
            self.balloons_by_page = {i: [] for i in range(len(self.pdf_doc))}
            self.page_combo.blockSignals(True)
            self.page_combo.clear()
            for i in range(len(self.pdf_doc)):
                self.page_combo.addItem(f"Sayfa {i + 1} / {len(self.pdf_doc)}")
            self.page_combo.blockSignals(False)
            self.current_page_idx = 0
            self.render_current_page()
            self.refresh_table()
        except Exception as e:
            QMessageBox.critical(self, "Hata", f"PDF açılırken hata oluştu:\n{e}")

    def change_page(self, idx):
        if self.pdf_doc is not None and idx >= 0:
            self.current_page_idx = idx
            self.render_current_page()

    def render_current_page(self):
        if self.pdf_doc is None:
            return
        page = self.pdf_doc.load_page(self.current_page_idx)
        pix = page.get_pixmap(dpi=self.dpi)
        fmt = QImage.Format.Format_RGBA8888 if pix.alpha else QImage.Format.Format_RGB888
        qimg = QImage(pix.samples, pix.width, pix.height, pix.stride, fmt)
        self.page_pixmap = QPixmap.fromImage(qimg)
        self.redraw_scene()

    def redraw_scene(self):
        self.view.scene.clear()
        if self.page_pixmap is None:
            return
        self.view.scene.addPixmap(self.page_pixmap)
        self.view.setSceneRect(QRectF(self.page_pixmap.rect()))

        show_box = self.chk_box.isChecked()
        for b in self.balloons_by_page.get(self.current_page_idx, []):
            if show_box:
                box_item = QGraphicsRectItem(b["rect"])
                box_item.setPen(QPen(QColor(220, 0, 0, 180), 1.5))
                self.view.scene.addItem(box_item)

            balloon_item = BalloonItem(b, self.balloon_radius, self)
            self.view.scene.addItem(balloon_item)

    def analyze_selection(self, scene_rect: QRectF):
        """Seçim kutusundaki görüntüyü analiz ederek Ana Ölçü ve varsa FCF (GD&T) satırlarını üretir."""
        page = self.pdf_doc.load_page(self.current_page_idx)
        pdf_rect = fitz.Rect(
            scene_rect.left() / self.scale_factor, scene_rect.top() / self.scale_factor,
            scene_rect.right() / self.scale_factor, scene_rect.bottom() / self.scale_factor,
        )

        clip_pix = page.get_pixmap(dpi=450, clip=pdf_rect)
        img_arr = np.frombuffer(clip_pix.samples, dtype=np.uint8).reshape(clip_pix.height, clip_pix.width, clip_pix.n)
        if clip_pix.n == 4:
            img_arr = img_arr[:, :, :3]
        gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)

        # 1. Görüntü içinde FCF (GD&T kontrol çerçevesi) dikdörtgenini bul
        _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fcf_box = None
        gh, gw = gray.shape
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w > gw * 0.35 and h > 14 and w > h * 1.8:
                if fcf_box is None or (w * h) > (fcf_box[2] * fcf_box[3]):
                    fcf_box = (x, y, w, h)

        detected_gdt = "TP"
        if fcf_box is not None:
            fx, fy, fw, fh = fcf_box
            fcf_roi = gray[fy:fy + fh, fx:fx + fw]
            _, fcf_bin = cv2.threshold(fcf_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            col_sums = np.sum(fcf_bin > 0, axis=0) / max(1, fh)
            split_x = int(fh * 1.05)
            for cx in range(max(6, int(fh * 0.55)), min(fw - 4, int(fh * 1.6))):
                if col_sums[cx] > 0.75:
                    split_x = cx
                    break
            symbol_cell = fcf_roi[:, :split_x]
            detected_gdt = classify_gdt_symbol_cell(symbol_cell)

        # 2. 2x Büyütme ile OCR çalıştır
        up_img = cv2.resize(img_arr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        ocr_items = []
        if OCR_ENGINE is not None:
            result, _ = OCR_ENGINE(up_img)
            if result:
                for item in result:
                    pts = item[0]
                    txt = item[1].strip()
                    if not txt:
                        continue
                    xs = [p[0] / 2.0 for p in pts]
                    ys = [p[1] / 2.0 for p in pts]
                    ocr_items.append({
                        "text": txt,
                        "x0": min(xs), "x1": max(xs),
                        "y0": min(ys), "y1": max(ys),
                        "yc": sum(ys) / 4.0
                    })

        dim_tokens = []
        fcf_tokens = []
        for it in ocr_items:
            if fcf_box is not None:
                fx, fy, fw, fh = fcf_box
                if (fy - 4) <= it["yc"] <= (fy + fh + 4):
                    fcf_tokens.append(it)
                    continue
            dim_tokens.append(it)

        dim_tokens.sort(key=lambda d: (round(d["yc"] / 12.0), d["x0"]))
        fcf_tokens.sort(key=lambda d: d["x0"])

        rows_out = []

        if dim_tokens:
            has_left_dia = False
            for dt in dim_tokens:
                if re.search(r"\d", dt["text"]):
                    if detect_diameter_symbol_left(gray, dt["x0"], dt["y0"], dt["y1"]):
                        has_left_dia = True
                        break

            dim_text = " ".join(t["text"] for t in dim_tokens)
            clean, m_type, nominal, plus_tol, minus_tol = parse_dimension_block(dim_text, force_dia=has_left_dia)
            rows_out.append({
                "raw": clean, "type": m_type, "nominal": nominal,
                "plus_tol": plus_tol, "minus_tol": minus_tol, "datum": ""
            })

        if fcf_box is not None or fcf_tokens:
            fcf_text = " ".join(t["text"] for t in fcf_tokens)
            clean, m_type, nominal, plus_tol, minus_tol, datum = parse_fcf_block(fcf_text, detected_gdt)
            rows_out.append({
                "raw": clean if clean else m_type, "type": m_type, "nominal": nominal,
                "plus_tol": plus_tol, "minus_tol": minus_tol, "datum": datum
            })

        if not rows_out:
            rows_out.append({"raw": "", "type": "DIST", "nominal": "", "plus_tol": "", "minus_tol": "", "datum": ""})

        return rows_out

    def renumber_all_balloons(self):
        counter = 1
        for p_idx in sorted(self.balloons_by_page.keys()):
            for b in self.balloons_by_page[p_idx]:
                b["num"] = counter
                counter += 1

    def add_balloon_from_rect(self, scene_rect: QRectF):
        self.sync_table_to_data()
        sub_rows = self.analyze_selection(scene_rect)

        cx = max(self.balloon_radius + 2, scene_rect.left() - self.balloon_radius * 0.6)
        cy = max(self.balloon_radius + 2, scene_rect.top() - self.balloon_radius * 0.6)

        self.balloons_by_page[self.current_page_idx].append({
            "num": 0,
            "page": self.current_page_idx + 1,
            "rect": scene_rect,
            "cx": cx,
            "cy": cy,
            "rows": sub_rows
        })
        self.renumber_all_balloons()
        self.redraw_scene()
        self.refresh_table()

    def sync_table_to_data(self):
        flat_refs = []
        for p_idx in sorted(self.balloons_by_page.keys()):
            for b in self.balloons_by_page[p_idx]:
                for sr in b["rows"]:
                    flat_refs.append(sr)

        if len(flat_refs) != self.table.rowCount():
            return

        for r_idx, sr in enumerate(flat_refs):
            sr["raw"] = self.table.item(r_idx, 2).text() if self.table.item(r_idx, 2) else ""
            combo = self.table.cellWidget(r_idx, 3)
            if isinstance(combo, QComboBox):
                sr["type"] = combo.currentText()
            sr["nominal"] = self.table.item(r_idx, 4).text() if self.table.item(r_idx, 4) else ""
            sr["plus_tol"] = self.table.item(r_idx, 5).text() if self.table.item(r_idx, 5) else ""
            sr["minus_tol"] = self.table.item(r_idx, 6).text() if self.table.item(r_idx, 6) else ""
            sr["datum"] = self.table.item(r_idx, 7).text() if self.table.item(r_idx, 7) else ""

    def refresh_table(self):
        self.table.setRowCount(0)
        for p_idx in sorted(self.balloons_by_page.keys()):
            for b in self.balloons_by_page[p_idx]:
                for sub_idx, sr in enumerate(b["rows"]):
                    row = self.table.rowCount()
                    self.table.insertRow(row)
                    b_label = str(b["num"]) if sub_idx == 0 else f"{b['num']}_{sub_idx:02d}"

                    vals = [b_label, str(b["page"]), sr["raw"], "", sr["nominal"], sr["plus_tol"], sr["minus_tol"], sr["datum"]]
                    for col, val in enumerate(vals):
                        if col == 3:
                            combo = QComboBox()
                            combo.addItems(GDT_TYPES)
                            combo.setCurrentText(sr["type"] if sr["type"] in GDT_TYPES else "DIST")
                            self.table.setCellWidget(row, col, combo)
                            continue
                        item = QTableWidgetItem(val)
                        if col in (0, 1):
                            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        self.table.setItem(row, col, item)

    def delete_last_balloon(self):
        if self.pdf_doc is None:
            return
        self.sync_table_to_data()
        curr = self.balloons_by_page.get(self.current_page_idx, [])
        if curr:
            curr.pop()
            self.renumber_all_balloons()
            self.redraw_scene()
            self.refresh_table()

    def delete_selected_row(self):
        row = self.table.currentRow()
        if row < 0:
            return
        self.sync_table_to_data()
        raw_label = self.table.item(row, 0).text()
        target_num = int(raw_label.split("_")[0])
        for p_idx in self.balloons_by_page:
            self.balloons_by_page[p_idx] = [b for b in self.balloons_by_page[p_idx] if b["num"] != target_num]
        self.renumber_all_balloons()
        self.redraw_scene()
        self.refresh_table()

    def export_csv(self):
        if self.pdf_doc is None:
            return
        self.sync_table_to_data()
        default_name = f"{Path(self.pdf_path).stem}_olculer.csv"
        save_path, _ = QFileDialog.getSaveFileName(self, "CSV Olarak Kaydet", default_name, "CSV Dosyası (*.csv)")
        if not save_path:
            return
        try:
            with open(save_path, mode="w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f, delimiter=",")
                writer.writerow(["Balon_No", "Sayfa", "Ham_Metin", "Tip", "Nominal", "Ust_Tol", "Alt_Tol", "Datum"])
                for p_idx in sorted(self.balloons_by_page.keys()):
                    for b in self.balloons_by_page[p_idx]:
                        for sub_idx, sr in enumerate(b["rows"]):
                            b_label = str(b["num"]) if sub_idx == 0 else f"{b['num']}_{sub_idx:02d}"
                            writer.writerow([
                                b_label, b["page"], sr["raw"], sr["type"],
                                sr["nominal"], sr["plus_tol"], sr["minus_tol"], sr["datum"]
                            ])
            QMessageBox.information(self, "Başarılı", f"Ölçü tablosu CSV (virgül ayırıcılı) kaydedildi:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self, "Hata", f"CSV kaydedilirken hata oluştu:\n{e}")

    def export_pdf(self):
        if self.pdf_doc is None:
            return
        self.sync_table_to_data()
        default_name = f"{Path(self.pdf_path).stem}_balonlu.pdf"
        save_path, _ = QFileDialog.getSaveFileName(self, "Balonlanmış PDF Farklı Kaydet", default_name, "PDF Dosyası (*.pdf)")
        if not save_path:
            return
        try:
            out_doc = fitz.open(self.pdf_path)
            show_box = self.chk_box.isChecked()
            pdf_r = self.balloon_radius / self.scale_factor

            for p_idx, balloons in self.balloons_by_page.items():
                page = out_doc.load_page(p_idx)
                for b in balloons:
                    if show_box:
                        s_rect = b["rect"]
                        pdf_rect = fitz.Rect(
                            s_rect.left() / self.scale_factor, s_rect.top() / self.scale_factor,
                            s_rect.right() / self.scale_factor, s_rect.bottom() / self.scale_factor,
                        )
                        page.draw_rect(pdf_rect, color=(0.85, 0, 0), width=0.8)

                    cx = b["cx"] / self.scale_factor
                    cy = b["cy"] / self.scale_factor
                    page.draw_circle(fitz.Point(cx, cy), pdf_r, color=(1, 1, 1), fill=(0.85, 0, 0), width=0.8)

                    text_str = str(b["num"])
                    font_size = max(5.5, pdf_r * 1.05 if len(text_str) < 3 else pdf_r * 0.85)
                    tw = fitz.get_text_length(text_str, fontname="helv", fontsize=font_size)
                    page.insert_text(
                        fitz.Point(cx - tw / 2, cy + font_size * 0.35),
                        text_str, fontname="helv", fontsize=font_size, color=(1, 1, 1)
                    )
            out_doc.save(save_path)
            out_doc.close()
            QMessageBox.information(self, "Başarılı", f"Balonlanmış PDF kaydedildi:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self, "Hata", f"PDF kaydedilirken hata oluştu:\n{e}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = HBTCMMApp()
    window.show()
    sys.exit(app.exec())
