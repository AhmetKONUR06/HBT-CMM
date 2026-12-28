import sys
import re
import csv
from pathlib import Path
import fitz
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QTableWidget, QTableWidgetItem,
    QGraphicsView, QGraphicsScene, QGraphicsRectItem, QGraphicsEllipseItem,
    QGraphicsTextItem, QGraphicsItem, QSplitter, QHeaderView, QMessageBox,
    QLabel, QComboBox, QSpinBox, QCheckBox, QFrame
)
from PyQt6.QtGui import QPixmap, QImage, QPen, QBrush, QColor, QFont, QPainter
from PyQt6.QtCore import Qt, QRectF, QPointF

try:
    from rapidocr_onnxruntime import RapidOCR
    OCR_ENGINE = RapidOCR()
except Exception:
    OCR_ENGINE = None

GDT_TYPES = ["DIST", "DIA", "TP", "PERP", "PAR", "FLAT", "PROF", "CONC", "RAD", "ANG"]


def detect_fcf_box_and_symbol(img_arr: np.ndarray):
    """
    Goruntude GD&T Kontrol Cercevesini (FCF) bulur.
    Geri donus: (fcf_y_top, fcf_y_bottom, gdt_symbol)
    Eger cerceve yoksa (None, None, "") doner.
    """
    try:
        if img_arr is None or img_arr.size == 0:
            return None, None, ""
        gray = np.mean(img_arr, axis=2) if img_arr.ndim == 3 else img_arr.astype(float)
        binary = (gray < 185).astype(np.uint8)
        h, w = binary.shape
        if h < 14 or w < 24:
            return None, None, ""

        # Yatay uzun cizgileri bul (FCF ust ve alt kenarlari)
        row_sums = np.sum(binary, axis=1)
        long_h = np.where(row_sums > w * 0.35)[0]
        if len(long_h) < 2:
            return None, None, ""

        # Birbirine yakin yatay pikselleri grupla
        h_bars = []
        grp = [int(long_h[0])]
        for y in long_h[1:]:
            if int(y) - grp[-1] <= 3:
                grp.append(int(y))
            else:
                h_bars.append(int(np.mean(grp)))
                grp = [int(y)]
        h_bars.append(int(np.mean(grp)))

        if len(h_bars) < 2:
            return None, None, ""

        # En belirgin FCF yatay ciftini bul (aralarinda makul yukseklik olan)
        fcf_y1, fcf_y2 = None, None
        for i in range(len(h_bars) - 1):
            y1 = h_bars[i]
            y2 = h_bars[i + 1]
            if 14 <= (y2 - y1) <= h * 0.85:
                # Bu aralikta dikey bolme cizgileri var mi kontrol et
                sub_bin = binary[y1:y2 + 1, :]
                col_sums = np.sum(sub_bin, axis=0)
                v_cols = np.where(col_sums > (y2 - y1) * 0.72)[0]
                if len(v_cols) >= 2:
                    fcf_y1, fcf_y2 = y1, y2
                    break

        if fcf_y1 is None or fcf_y2 is None:
            return None, None, ""

        # Dikey bolme cizgilerini grupla
        sub_bin = binary[fcf_y1:fcf_y2 + 1, :]
        col_sums = np.sum(sub_bin, axis=0)
        v_raw = np.where(col_sums > (fcf_y2 - fcf_y1) * 0.72)[0]
        v_bars = []
        v_grp = [int(v_raw[0])]
        for x in v_raw[1:]:
            if int(x) - v_grp[-1] <= 3:
                v_grp.append(int(x))
            else:
                v_bars.append(int(np.mean(v_grp)))
                v_grp = [int(x)]
        v_bars.append(int(np.mean(v_grp)))

        if len(v_bars) < 2:
            return fcf_y1, fcf_y2, ""

        # Ilk kutucugun icini kirp (sembol bolgesi)
        x1 = v_bars[0] + 3
        x2 = v_bars[1] - 3
        y1 = fcf_y1 + 3
        y2 = fcf_y2 - 3
        if x2 <= x1 + 5 or y2 <= y1 + 5:
            return fcf_y1, fcf_y2, ""

        cell = binary[y1:y2, x1:x2]
        # Bos kenarlari kirp (tight bounding box)
        ys, xs = np.where(cell > 0)
        if len(ys) < 6 or len(xs) < 6:
            return fcf_y1, fcf_y2, ""
        sym = cell[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        sh, sw = sym.shape
        if sh < 5 or sw < 5:
            return fcf_y1, fcf_y2, ""

        # Geometrik ozellik cikarimi
        bottom_row = np.sum(sym[int(sh * 0.78):, :], axis=1)
        has_bottom = (np.max(bottom_row) > sw * 0.65) if len(bottom_row) > 0 else False

        top_row = np.sum(sym[:max(1, int(sh * 0.22)), :], axis=1)
        has_top = (np.max(top_row) > sw * 0.65) if len(top_row) > 0 else False

        mid_col = np.sum(sym[:, int(sw * 0.40):max(int(sw * 0.40) + 1, int(sw * 0.60))], axis=0)
        has_mid_v = (np.max(mid_col) > sh * 0.65) if len(mid_col) > 0 else False

        mid_row = np.sum(sym[int(sh * 0.40):max(int(sh * 0.40) + 1, int(sh * 0.60)), :], axis=1)
        has_mid_h = (np.max(mid_row) > sw * 0.65) if len(mid_row) > 0 else False

        # 1. Diklik (PERP): Alt yatay cizgi + orta dikey cizgi
        if has_bottom and has_mid_v and not has_top:
            return fcf_y1, fcf_y2, "PERP"

        # 2. Yuzey Profili (PROF - yarim daire) vs Duzluk (FLAT - paralelkenar):
        # Yarim dairede alt yatay taban vardir, ustte tek tepe noktasi daralir (ust genislik < sw * 0.45)
        if has_bottom and not has_mid_v:
            top_width = np.sum(sym[:max(1, int(sh * 0.25)), :]) / max(1, int(sh * 0.25))
            if top_width < sw * 0.52:
                return fcf_y1, fcf_y2, "PROF"
            return fcf_y1, fcf_y2, "FLAT"

        # 3. Konum (TP - arti ve daire): Orta dikey + orta yatay cizgi, alt taban yok
        if has_mid_v and has_mid_h and not has_bottom and not has_top:
            return fcf_y1, fcf_y2, "TP"

        # 4. Paralellik (PAR - //): Taban ve orta yatay yok, egik paralel cizgiler
        if not has_bottom and not has_mid_h:
            return fcf_y1, fcf_y2, "PAR"

        return fcf_y1, fcf_y2, ""
    except Exception:
        return None, None, ""


def normalize_metrology_text(text: str, is_gdt: bool = False) -> str:
    """OCR kaynakli sembol hatalarini temizler."""
    s = " ".join(text.replace("
", " ").split())
    if not s:
        return ""

    # OCR'in Ø yerine okudugu 0 karakterini duzelt:
    # Orn: "044.45" -> "Ø44.45", "0100" -> "Ø100", "8X08" -> "8X Ø8"
    # Ondalikli 0.08 veya 0.15 gibi sayilara (0. ile baslayanlara) dokunma!
    s = re.sub(r"(?:^|(?<=\s)|(?<=X)|(?<=x))0(?=[1-9]\d*(?:[.,]\d+)?)", "Ø", s)

    if is_gdt:
        # FCF icinde OCR'in diklik/sembol yerine okudugu bastaki tek '1', 'I', '|' karakterlerini sil
        s = re.sub(r"^[1Il|/\]+\s*(?=[Ø0]?\d)", "", s)
        # TP icinde OCR'in Ø0.1 yerine 00.1 veya 00.15 okudugu durumlari duzelt
        s = re.sub(r"0(0[.,]\d+)", r"Ø", s)

    return s


def parse_tolerances(text_part: str):
    """PC-DMIS kurallarina gore Nominal, +Tol ve -Tol ayristirir."""
    nominal, plus_tol, minus_tol = "", "", ""

    # 1. Simetrik tolerans: 50 ±0.2 veya R3 ±0.8
    pm = re.search(r"(\d+(?:[.,]\d+)?)\s*[±]\s*(\d+(?:[.,]\d+)?)", text_part)
    if pm:
        nominal = pm.group(1).replace(",", ".")
        plus_tol = minus_tol = pm.group(2).replace(",", ".")
        return nominal, plus_tol, minus_tol

    # 2. Cift isaretli toleranslar (+0.15 -0.03 | +0.1 +0.05 | -0.1 -0.2 | +0.1 0)
    # Once nominal sayiyi bul, sonra kalan kisimda iki tolerans degeri ara
    nom_match = re.search(r"(?:[Ø⌀R]\s*)?(\d+(?:[.,]\d+)?)", text_part)
    if nom_match:
        nominal = nom_match.group(1).replace(",", ".")
        rest = text_part[nom_match.end():]
        tol_tokens = re.findall(r"([+-]\s*\d+(?:[.,]\d+)?|0)", rest)
        if len(tol_tokens) >= 2:
            try:
                v1 = float(tol_tokens[0].replace(" ", "").replace(",", "."))
                v2 = float(tol_tokens[1].replace(" ", "").replace(",", "."))
                upper = max(v1, v2)
                lower = min(v1, v2)
                plus_tol = f"{upper:g}"
                minus_val = -lower if lower != 0 else 0.0
                minus_tol = f"{minus_val:g}"
                return nominal, plus_tol, minus_tol
            except ValueError:
                pass

    # 3. Tek sayi
    if nominal:
        return nominal, plus_tol, minus_tol
    num = re.search(r"(\d+(?:[.,]\d+)?)", text_part)
    if num:
        nominal = num.group(1).replace(",", ".")
    return nominal, plus_tol, minus_tol


def extract_datums(text_part: str) -> str:
    """Datum harflerini ayiklar, (M), (L), (S), (P) modifikatörlerini ayirir."""
    cleaned = re.sub(r"[ⓂⓁⓈⓅ]|\([MLSP]\)", " ", text_part)
    # Tek basina duran M veya L harfi son karakterse ve onunde sayi varsa malzeme durumudur
    cleaned = re.sub(r"(?<=\d)\s*[MLSP]", " ", cleaned)
    tokens = re.findall(r"([A-Z])", cleaned)
    filtered = [d for d in tokens if d not in ("R", "X", "M", "L", "S", "P")]
    return "-".join(dict.fromkeys(filtered)) if filtered else ""


def detect_dimension_type(text: str) -> str:
    up = text.upper()
    if "Ø" in text or "⌀" in text or "DIA" in up:
        return "DIA"
    if re.search(r"(?:^|\s|\dX)R\s*\d", up):
        return "RAD"
    if "°" in text:
        return "ANG"
    return "DIST"


def detect_gdt_from_text(text: str) -> str:
    up = text.upper()
    if any(k in up for k in ("POS", "⌖", "TRUE")):
        return "TP"
    if any(k in up for k in ("PERP", "⟂")):
        return "PERP"
    if any(k in up for k in ("PAR", "∥", "//")):
        return "PAR"
    if any(k in up for k in ("FLAT", "⏥")):
        return "FLAT"
    if any(k in up for k in ("PROF", "⌓")):
        return "PROF"
    if any(k in up for k in ("CONC", "◎")):
        return "CONC"
    return ""


def build_metrology_entries(dim_text: str, gdt_text: str, visual_gdt: str) -> list:
    """Olcu metni ve GD&T metninden 1 veya 2 (ana + _01) tablo kaydi olusturur."""
    entries = []
    dim_clean = normalize_metrology_text(dim_text, is_gdt=False)
    gdt_clean = normalize_metrology_text(gdt_text, is_gdt=True)

    # Durum 1: Hem olcu hem GD&T var (Orn: ustte Ø44.45 +0.15 -0.03, altta PERP 0.08 M A)
    if dim_clean and gdt_clean:
        d_type = detect_dimension_type(dim_clean)
        nom1, p1, m1 = parse_tolerances(dim_clean)
        dat1 = extract_datums(dim_clean)
        entries.append({
            "raw": dim_clean, "type": d_type, "nominal": nom1,
            "plus_tol": p1, "minus_tol": m1, "datum": dat1
        })

        g_type = visual_gdt if visual_gdt else detect_gdt_from_text(gdt_clean)
        if not g_type:
            g_type = "TP"
        nom2, p2, m2 = parse_tolerances(gdt_clean)
        if nom2 and not p2:
            p2 = nom2
            nom2 = "0"
            m2 = "0"
        dat2 = extract_datums(gdt_clean)
        entries.append({
            "raw": gdt_clean, "type": g_type, "nominal": nom2,
            "plus_tol": p2, "minus_tol": m2, "datum": dat2
        })
        return entries

    # Durum 2: Sadece GD&T cercevesi secilmis
    if gdt_clean and not dim_clean:
        g_type = visual_gdt if visual_gdt else detect_gdt_from_text(gdt_clean)
        if not g_type:
            g_type = "TP"
        nom, p_tol, m_tol = parse_tolerances(gdt_clean)
        if nom and not p_tol:
            p_tol = nom
            nom = "0"
            m_tol = "0"
        dat = extract_datums(gdt_clean)
        entries.append({
            "raw": gdt_clean, "type": g_type, "nominal": nom,
            "plus_tol": p_tol, "minus_tol": m_tol, "datum": dat
        })
        return entries

    # Durum 3: Sadece normal olcu secilmis (veya FCF tespit edilemedi ama metinde GD&T var)
    text_only = dim_clean
    g_type = visual_gdt if visual_gdt else detect_gdt_from_text(text_only)
    if g_type:
        nom, p_tol, m_tol = parse_tolerances(text_only)
        if nom and not p_tol:
            p_tol = nom
            nom = "0"
            m_tol = "0"
        dat = extract_datums(text_only)
        entries.append({
            "raw": text_only, "type": g_type, "nominal": nom,
            "plus_tol": p_tol, "minus_tol": m_tol, "datum": dat
        })
    else:
        d_type = detect_dimension_type(text_only)
        nom, p_tol, m_tol = parse_tolerances(text_only)
        dat = extract_datums(text_only)
        entries.append({
            "raw": text_only, "type": d_type, "nominal": nom,
            "plus_tol": p_tol, "minus_tol": m_tol, "datum": dat
        })
    return entries


class DraggableBalloonItem(QGraphicsEllipseItem):
    def __init__(self, balloon_dict: dict, radius: float):
        super().__init__(-radius, -radius, radius * 2, radius * 2)
        self.balloon_dict = balloon_dict
        self.setBrush(QBrush(QColor(220, 0, 0)))
        self.setPen(QPen(QColor(255, 255, 255), 2))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setZValue(10)

        self.label = QGraphicsTextItem(str(balloon_dict["num"]), self)
        self.label.setDefaultTextColor(QColor(255, 255, 255))
        font_pt = max(7, int(radius * 0.62))
        self.label.setFont(QFont("Arial", font_pt, QFont.Weight.Bold))
        t_rect = self.label.boundingRect()
        self.label.setPos(-t_rect.width() / 2, -t_rect.height() / 2)
        self.setPos(balloon_dict["cx"], balloon_dict["cy"])

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.balloon_dict["cx"] = value.x()
            self.balloon_dict["cy"] = value.y()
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
            if isinstance(clicked_item, (DraggableBalloonItem, QGraphicsTextItem)):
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
        self.setWindowTitle("HBT-CMM v3 | Teknik Resim Balonlama & PC-DMIS Metroloji İstasyonu")
        self.resize(1520, 920)
        self.pdf_doc = None
        self.pdf_path = ""
        self.current_page_idx = 0
        self.dpi = 250
        self.scale_factor = self.dpi / 72.0
        self.page_pixmap = None
        self.balloons_by_page = {}
        self.init_ui()
        self.open_pdf()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(6, 4, 6, 6)
        main_layout.setSpacing(4)

        # Sabit yukseklikli kompakt ust arac cubugu (gereksiz bosluk yok)
        toolbar_frame = QFrame()
        toolbar_frame.setFixedHeight(42)
        toolbar = QHBoxLayout(toolbar_frame)
        toolbar.setContentsMargins(2, 2, 2, 2)
        toolbar.setSpacing(8)

        btn_open = QPushButton("PDF Yükle")
        btn_open.clicked.connect(self.open_pdf)

        self.page_combo = QComboBox()
        self.page_combo.currentIndexChanged.connect(self.change_page)

        btn_undo = QPushButton("Son Balonu Sil")
        btn_undo.clicked.connect(self.delete_last_balloon)

        btn_del_sel = QPushButton("Seçili Balonu Sil")
        btn_del_sel.clicked.connect(self.delete_selected_row)

        lbl_size = QLabel("Balon Boyutu:")
        self.size_spin = QSpinBox()
        self.size_spin.setRange(8, 40)
        self.size_spin.setValue(14)
        self.size_spin.valueChanged.connect(self.redraw_scene)

        self.chk_show_box = QCheckBox("Seçim Çerçevesini Göster")
        self.chk_show_box.setChecked(True)
        self.chk_show_box.stateChanged.connect(self.redraw_scene)

        btn_csv = QPushButton("CSV İndir")
        btn_csv.setStyleSheet("background-color: #1e7e34; color: white; font-weight: bold; padding: 5px 12px;")
        btn_csv.clicked.connect(self.export_csv)

        btn_pdf = QPushButton("Balonlanmış PDF Kaydet")
        btn_pdf.setStyleSheet("background-color: #c82333; color: white; font-weight: bold; padding: 5px 12px;")
        btn_pdf.clicked.connect(self.export_pdf)

        info_lbl = QLabel("Sol Tık Sürükle: Balonla | Balona Basılı Tut: Taşı | Tekerlek: Zoom | Sağ Tık: Kaydır")
        info_lbl.setStyleSheet("color: #bbbbbb; font-style: italic;")

        for w in (
            btn_open, QLabel("Sayfa:"), self.page_combo, btn_undo, btn_del_sel,
            lbl_size, self.size_spin, self.chk_show_box, btn_csv, btn_pdf, info_lbl
        ):
            toolbar.addWidget(w)
        toolbar.addStretch()
        main_layout.addWidget(toolbar_frame)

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
        for col, width in enumerate([58, 45, 145, 78, 70, 60, 60]):
            self.table.setColumnWidth(col, width)

        right_layout.addWidget(self.table)
        splitter.addWidget(right_panel)
        splitter.setSizes([950, 560])
        main_layout.addWidget(splitter, stretch=1)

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

        radius = float(self.size_spin.value())
        show_box = self.chk_show_box.isChecked()

        for b in self.balloons_by_page.get(self.current_page_idx, []):
            if show_box:
                box_item = QGraphicsRectItem(b["rect"])
                box_item.setPen(QPen(QColor(220, 0, 0, 160), 1.5))
                self.view.scene.addItem(box_item)

            balloon_item = DraggableBalloonItem(b, radius)
            self.view.scene.addItem(balloon_item)

    def extract_dim_and_gdt_texts(self, scene_rect: QRectF):
        page = self.pdf_doc.load_page(self.current_page_idx)
        pdf_rect = fitz.Rect(
            scene_rect.left() / self.scale_factor, scene_rect.top() / self.scale_factor,
            scene_rect.right() / self.scale_factor, scene_rect.bottom() / self.scale_factor,
        )

        # Yuksek cozunurlukte kirpilmis goruntuden FCF sinirlari ve GD&T sembolu tespiti
        clip_pix = page.get_pixmap(dpi=400, clip=pdf_rect)
        img_arr = np.frombuffer(clip_pix.samples, dtype=np.uint8).reshape(
            clip_pix.height, clip_pix.width, clip_pix.n
        )
        if clip_pix.n == 4:
            img_arr = img_arr[:, :, :3]

        fcf_y1, fcf_y2, visual_gdt = detect_fcf_box_and_symbol(img_arr)

        # 1. Vektorel PDF metni varsa kelime/blok bazli Y koordinati ile ayir
        words = page.get_text("words", clip=pdf_rect)
        if words:
            # words -> (x0, y0, x1, y1, "word", block, line, word_no)
            scale_400 = 400.0 / 72.0
            dim_words = []
            gdt_words = []
            for w in sorted(words, key=lambda item: (round(item[1], 1), item[0])):
                wy_center_400 = ((w[1] + w[3]) / 2.0 - pdf_rect.y0) * scale_400
                if fcf_y1 is not None and fcf_y2 is not None and (fcf_y1 - 4 <= wy_center_400 <= fcf_y2 + 4):
                    gdt_words.append(w[4])
                else:
                    dim_words.append(w[4])
            return " ".join(dim_words), " ".join(gdt_words), visual_gdt

        # 2. OCR ile oku ve FCF Y-sinirlarina gore olcu / GD&T olarak ayir
        if OCR_ENGINE is not None:
            result, _ = OCR_ENGINE(img_arr)
            if result:
                dim_tokens = []
                gdt_tokens = []
                # Soldan saga ve yukaridan asagiya makul sirada birlestir
                sorted_res = sorted(result, key=lambda r: (int(r[0][0][1] // 12), r[0][0][0]))
                for item in sorted_res:
                    box = item[0]
                    txt = item[1].strip()
                    y_center = (box[0][1] + box[2][1]) / 2.0
                    if fcf_y1 is not None and fcf_y2 is not None and (fcf_y1 - 5 <= y_center <= fcf_y2 + 5):
                        gdt_tokens.append(txt)
                    else:
                        dim_tokens.append(txt)
                return " ".join(dim_tokens), " ".join(gdt_tokens), visual_gdt

        return "", "", visual_gdt

    def renumber_all_balloons(self):
        counter = 1
        for p_idx in sorted(self.balloons_by_page.keys()):
            for b in self.balloons_by_page[p_idx]:
                b["num"] = counter
                for idx, sub in enumerate(b["entries"]):
                    sub["balloon_id"] = f"{counter}" if idx == 0 else f"{counter}_{idx:02d}"
                counter += 1

    def add_balloon_from_rect(self, scene_rect: QRectF):
        self.sync_table_to_data()
        dim_text, gdt_text, visual_gdt = self.extract_dim_and_gdt_texts(scene_rect)
        entries = build_metrology_entries(dim_text, gdt_text, visual_gdt)

        radius = float(self.size_spin.value())
        cx = max(radius + 2, scene_rect.left() - radius * 0.7)
        cy = max(radius + 2, scene_rect.top() - radius * 0.7)

        self.balloons_by_page[self.current_page_idx].append({
            "num": 0,
            "page": self.current_page_idx + 1,
            "rect": scene_rect,
            "cx": cx,
            "cy": cy,
            "entries": entries,
        })
        self.renumber_all_balloons()
        self.redraw_scene()
        self.refresh_table()

    def sync_table_to_data(self):
        all_entries = []
        for p_idx in sorted(self.balloons_by_page.keys()):
            for b in self.balloons_by_page[p_idx]:
                for sub in b["entries"]:
                    all_entries.append(sub)

        if len(all_entries) != self.table.rowCount():
            return

        for r_idx, sub in enumerate(all_entries):
            raw_item = self.table.item(r_idx, 2)
            sub["raw"] = raw_item.text() if raw_item else ""

            type_widget = self.table.cellWidget(r_idx, 3)
            if isinstance(type_widget, QComboBox):
                sub["type"] = type_widget.currentText()

            for c_offset, k in enumerate(("nominal", "plus_tol", "minus_tol", "datum")):
                item = self.table.item(r_idx, c_offset + 4)
                sub[k] = item.text() if item else ""

    def refresh_table(self):
        self.table.setRowCount(0)
        for p_idx in sorted(self.balloons_by_page.keys()):
            for b in self.balloons_by_page[p_idx]:
                for sub in b["entries"]:
                    row = self.table.rowCount()
                    self.table.insertRow(row)

                    id_item = QTableWidgetItem(sub.get("balloon_id", str(b["num"])))
                    id_item.setFlags(id_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    id_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.table.setItem(row, 0, id_item)

                    pg_item = QTableWidgetItem(str(b["page"]))
                    pg_item.setFlags(pg_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    pg_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.table.setItem(row, 1, pg_item)

                    self.table.setItem(row, 2, QTableWidgetItem(sub.get("raw", "")))

                    combo = QComboBox()
                    combo.addItems(GDT_TYPES)
                    curr_t = sub.get("type", "DIST")
                    idx_t = combo.findText(curr_t)
                    if idx_t >= 0:
                        combo.setCurrentIndex(idx_t)
                    self.table.setCellWidget(row, 3, combo)

                    for c_offset, k in enumerate(("nominal", "plus_tol", "minus_tol", "datum")):
                        self.table.setItem(row, c_offset + 4, QTableWidgetItem(sub.get(k, "")))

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
        id_text = self.table.item(row, 0).text()
        target_num = int(id_text.split("_")[0])
        for p_idx in self.balloons_by_page:
            self.balloons_by_page[p_idx] = [
                b for b in self.balloons_by_page[p_idx] if b["num"] != target_num
            ]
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
                writer = csv.writer(f, delimiter=";")
                writer.writerow(["Balon_No", "Sayfa", "Ham_Metin", "Tip", "Nominal", "Ust_Tol", "Alt_Tol", "Datum"])
                for p_idx in sorted(self.balloons_by_page.keys()):
                    for b in self.balloons_by_page[p_idx]:
                        for sub in b["entries"]:
                            writer.writerow([
                                sub.get("balloon_id", b["num"]),
                                b["page"],
                                sub.get("raw", ""),
                                sub.get("type", ""),
                                sub.get("nominal", ""),
                                sub.get("plus_tol", ""),
                                sub.get("minus_tol", ""),
                                sub.get("datum", ""),
                            ])
            QMessageBox.information(self, "Başarılı", f"Ölçü tablosu CSV olarak kaydedildi:\n{save_path}")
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
            show_box = self.chk_show_box.isChecked()
            pdf_radius = float(self.size_spin.value()) / self.scale_factor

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
                    page.draw_circle(fitz.Point(cx, cy), pdf_radius, color=(1, 1, 1), fill=(0.85, 0, 0), width=0.8)

                    text_str = str(b["num"])
                    font_size = max(5.0, pdf_radius * 1.15 if len(text_str) < 3 else pdf_radius * 0.9)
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
