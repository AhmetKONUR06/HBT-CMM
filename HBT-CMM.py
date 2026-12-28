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
    QLabel, QComboBox, QSpinBox, QCheckBox
)
from PyQt6.QtGui import QPixmap, QImage, QPen, QBrush, QColor, QFont, QPainter
from PyQt6.QtCore import Qt, QRectF, QPointF

try:
    from rapidocr_onnxruntime import RapidOCR
    OCR_ENGINE = RapidOCR()
except Exception:
    OCR_ENGINE = None

GDT_TYPES = ["DIST", "DIA", "TP", "PERP", "PAR", "FLAT", "PROF", "CONC", "RAD", "ANG"]


def detect_gdt_symbol_from_image(img_arr: np.ndarray) -> str:
    try:
        if img_arr is None or img_arr.size == 0:
            return ""
        gray = np.mean(img_arr, axis=2) if img_arr.ndim == 3 else img_arr.astype(float)
        binary = (gray < 180).astype(np.uint8)
        h, w = binary.shape
        if h < 12 or w < 20:
            return ""

        col_sums = np.sum(binary, axis=0)
        v_lines = np.where(col_sums > h * 0.65)[0]
        if len(v_lines) < 2:
            return ""

        x_start = int(v_lines[0]) + 2
        x_end = x_start
        for x in v_lines:
            if x > x_start + int(h * 0.55):
                x_end = int(x) - 2
                break
        if x_end <= x_start + 5:
            return ""

        row_sums = np.sum(binary[:, x_start:x_end], axis=1)
        h_lines = np.where(row_sums > (x_end - x_start) * 0.65)[0]
        y_start = int(h_lines[0]) + 2 if len(h_lines) > 0 else 2
        y_end = int(h_lines[-1]) - 2 if len(h_lines) > 1 else h - 2
        if y_end <= y_start + 5:
            return ""

        cell = binary[y_start:y_end, x_start:x_end]
        ch, cw = cell.shape
        if ch < 6 or cw < 6 or np.sum(cell) < 5:
            return ""

        bottom_band = np.sum(cell[int(ch * 0.72):, :], axis=1)
        has_bottom_bar = np.max(bottom_band) > cw * 0.55 if len(bottom_band) > 0 else False

        mid_col_band = np.sum(cell[:, int(cw * 0.38):int(cw * 0.62)], axis=0)
        has_mid_vertical = np.max(mid_col_band) > ch * 0.55 if len(mid_col_band) > 0 else False

        mid_row_band = np.sum(cell[int(ch * 0.38):int(ch * 0.62), :], axis=1)
        has_mid_horizontal = np.max(mid_row_band) > cw * 0.55 if len(mid_row_band) > 0 else False

        if has_bottom_bar and has_mid_vertical:
            return "PERP"
        if has_bottom_bar and not has_mid_vertical:
            return "FLAT"
        if has_mid_vertical and has_mid_horizontal and not has_bottom_bar:
            return "TP"

        if not has_bottom_bar and not has_mid_horizontal:
            diag_score = 0
            for offset in range(-cw // 3, cw // 3):
                diag = np.diagonal(cell, offset=offset)
                if len(diag) > ch * 0.5 and np.sum(diag) > len(diag) * 0.65:
                    diag_score += 1
            if diag_score >= 2:
                return "PAR"

        center_val = cell[ch // 2, cw // 2]
        if center_val == 0 and has_mid_vertical and has_mid_horizontal:
            return "CONC"

        return ""
    except Exception:
        return ""


def parse_tolerances(text_part: str):
    nominal, plus_tol, minus_tol = "", "", ""

    pm = re.search(r"(\d+(?:[.,]\d+)?)\s*[±]\s*(\d+(?:[.,]\d+)?)", text_part)
    if pm:
        nominal = pm.group(1).replace(",", ".")
        plus_tol = minus_tol = pm.group(2).replace(",", ".")
        return nominal, plus_tol, minus_tol

    dual = re.search(
        r"(\d+(?:[.,]\d+)?)\s*([+-]\s*\d+(?:[.,]\d+)?|0)\s*([+-]\s*\d+(?:[.,]\d+)?|0)",
        text_part
    )
    if dual:
        nominal = dual.group(1).replace(",", ".")
        t1_str = dual.group(2).replace(" ", "").replace(",", ".")
        t2_str = dual.group(3).replace(" ", "").replace(",", ".")
        try:
            v1 = float(t1_str)
            v2 = float(t2_str)
            upper = max(v1, v2)
            lower = min(v1, v2)
            plus_tol = f"{upper:g}"
            minus_val = -lower if lower != 0 else 0.0
            minus_tol = f"{minus_val:g}"
            return nominal, plus_tol, minus_tol
        except ValueError:
            pass

    num = re.search(r"(\d+(?:[.,]\d+)?)", text_part)
    if num:
        nominal = num.group(1).replace(",", ".")
    return nominal, plus_tol, minus_tol


def extract_datums(text_part: str) -> str:
    cleaned = re.sub(r"[ⓂⓁⓈⓅ]|\([MLSP]\)", " ", text_part)
    tokens = re.findall(r"([A-Z])", cleaned)
    filtered = [d for d in tokens if d not in ("R", "X")]
    return "-".join(dict.fromkeys(filtered)) if filtered else ""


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


def parse_metrology_entries(raw_lines: list, visual_gdt: str = "") -> list:
    if not raw_lines:
        raw_lines = [""]

    entries = []
    cleaned_lines = []
    for line in raw_lines:
        s = " ".join(line.replace("\n", " ").split())
        if not s:
            continue
        s = re.sub(r"(?:^|(?<=\s)|(?<=X))0(?=[1-9]\d*(?:[.,]\d+)?)", "Ø", s)
        if visual_gdt in ("PERP", "TP", "FLAT", "PAR", "CONC"):
            s = re.sub(r"^[1Il|]\s*(?=[Ø0]\d)", "", s)
        cleaned_lines.append(s)

    if not cleaned_lines:
        cleaned_lines = [""]

    if len(cleaned_lines) >= 2:
        line1 = cleaned_lines[0]
        line2 = " ".join(cleaned_lines[1:])

        t1 = "DIA" if ("Ø" in line1 or "⌀" in line1 or "DIA" in line1.upper()) else (
            "RAD" if re.search(r"R\s*\d", line1.upper()) else (
                "ANG" if "°" in line1 else "DIST"
            )
        )
        nom1, p1, m1 = parse_tolerances(line1)
        dat1 = extract_datums(line1)
        entries.append({
            "raw": line1, "type": t1, "nominal": nom1,
            "plus_tol": p1, "minus_tol": m1, "datum": dat1
        })

        t2 = visual_gdt if visual_gdt else detect_gdt_from_text(line2)
        if not t2:
            t2 = "TP"
        nom2, p2, m2 = parse_tolerances(line2)
        if nom2 and not p2:
            p2 = nom2
            nom2 = "0"
            m2 = "0"
        dat2 = extract_datums(line2)
        entries.append({
            "raw": line2, "type": t2, "nominal": nom2,
            "plus_tol": p2, "minus_tol": m2, "datum": dat2
        })
        return entries

    single = cleaned_lines[0]
    gdt_type = visual_gdt if visual_gdt else detect_gdt_from_text(single)
    if gdt_type:
        nom, p_tol, m_tol = parse_tolerances(single)
        if nom and not p_tol:
            p_tol = nom
            nom = "0"
            m_tol = "0"
        dat = extract_datums(single)
        entries.append({
            "raw": single, "type": gdt_type, "nominal": nom,
            "plus_tol": p_tol, "minus_tol": m_tol, "datum": dat
        })
    else:
        m_type = "DIA" if ("Ø" in single or "⌀" in single or "DIA" in single.upper()) else (
            "RAD" if re.search(r"R\s*\d", single.upper()) else (
                "ANG" if "°" in single else "DIST"
            )
        )
        nom, p_tol, m_tol = parse_tolerances(single)
        dat = extract_datums(single)
        entries.append({
            "raw": single, "type": m_type, "nominal": nom,
            "plus_tol": p_tol, "minus_tol": m_tol, "datum": dat
        })
    return entries


class DraggableBalloonItem(QGraphicsEllipseItem):
    def __init__(self, balloon_dict: dict, radius: float, on_move_callback):
        super().__init__(-radius, -radius, radius * 2, radius * 2)
        self.balloon_dict = balloon_dict
        self.radius = radius
        self.on_move_callback = on_move_callback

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
            pos = value
            self.balloon_dict["cx"] = pos.x()
            self.balloon_dict["cy"] = pos.y()
            if self.on_move_callback:
                self.on_move_callback()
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
        self.setWindowTitle("HBT-CMM v2 | Teknik Resim Balonlama & PC-DMIS Metroloji İstasyonu")
        self.resize(1500, 900)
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

        toolbar = QHBoxLayout()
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
        btn_csv.setStyleSheet("background-color: #1e7e34; color: white; font-weight: bold; padding: 6px 12px;")
        btn_csv.clicked.connect(self.export_csv)

        btn_pdf = QPushButton("Balonlanmış PDF Kaydet")
        btn_pdf.setStyleSheet("background-color: #c82333; color: white; font-weight: bold; padding: 6px 12px;")
        btn_pdf.clicked.connect(self.export_pdf)

        info_lbl = QLabel("  Sol Tık Sürükle: Balonla | Balona Basılı Tut: Taşı | Tekerlek: Zoom | Sağ Tık: Kaydır")
        info_lbl.setStyleSheet("color: #aaaaaa; font-style: italic;")

        for w in (
            btn_open, QLabel("Sayfa:"), self.page_combo, btn_undo, btn_del_sel,
            lbl_size, self.size_spin, self.chk_show_box, btn_csv, btn_pdf, info_lbl
        ):
            toolbar.addWidget(w)
        toolbar.addStretch()
        main_layout.addLayout(toolbar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.view = DrawingGraphicsView(self)
        splitter.addWidget(self.view)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        lbl_table = QLabel("Balonlanan Ölçüler (Tip açılır listeden seçilebilir, hücreler çift tıklanarak düzenlenebilir)")
        lbl_table.setStyleSheet("font-weight: bold; padding: 4px;")
        right_layout.addWidget(lbl_table)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Balon", "Sayfa", "Ham Metin", "Tip", "Nominal", "+Tol", "-Tol", "Datum"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        for col, width in enumerate([60, 48, 150, 75, 72, 62, 62]):
            self.table.setColumnWidth(col, width)

        right_layout.addWidget(self.table)
        splitter.addWidget(right_panel)
        splitter.setSizes([930, 570])
        main_layout.addWidget(splitter)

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
                box_item.setPen(QPen(QColor(220, 0, 0, 150), 1.5))
                self.view.scene.addItem(box_item)

            balloon_item = DraggableBalloonItem(b, radius, None)
            self.view.scene.addItem(balloon_item)

    def extract_lines_and_gdt(self, scene_rect: QRectF):
        page = self.pdf_doc.load_page(self.current_page_idx)
        pdf_rect = fitz.Rect(
            scene_rect.left() / self.scale_factor, scene_rect.top() / self.scale_factor,
            scene_rect.right() / self.scale_factor, scene_rect.bottom() / self.scale_factor,
        )

        clip_pix = page.get_pixmap(dpi=400, clip=pdf_rect)
        img_arr = np.frombuffer(clip_pix.samples, dtype=np.uint8).reshape(
            clip_pix.height, clip_pix.width, clip_pix.n
        )
        if clip_pix.n == 4:
            img_arr = img_arr[:, :, :3]

        visual_gdt = detect_gdt_symbol_from_image(img_arr)

        vec_text = page.get_text("text", clip=pdf_rect).strip()
        if vec_text:
            lines = [ln.strip() for ln in vec_text.splitlines() if ln.strip()]
            return lines, visual_gdt

        if OCR_ENGINE is not None:
            result, _ = OCR_ENGINE(img_arr)
            if result:
                sorted_res = sorted(result, key=lambda r: r[0][0][1])
                grouped_lines = []
                current_y = None
                current_texts = []
                for item in sorted_res:
                    y_top = item[0][0][1]
                    txt = item[1].strip()
                    if current_y is None or abs(y_top - current_y) < 18:
                        current_texts.append(txt)
                        if current_y is None:
                            current_y = y_top
                    else:
                        grouped_lines.append(" ".join(current_texts))
                        current_texts = [txt]
                        current_y = y_top
                if current_texts:
                    grouped_lines.append(" ".join(current_texts))
                return grouped_lines, visual_gdt

        return [], visual_gdt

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
        lines, visual_gdt = self.extract_lines_and_gdt(scene_rect)
        entries = parse_metrology_entries(lines, visual_gdt)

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
                    if curr_t in GDT_TYPES:
                        combo.setCurrentText(curr_t)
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
