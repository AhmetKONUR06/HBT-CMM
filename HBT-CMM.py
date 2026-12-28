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
    QGraphicsTextItem, QSplitter, QHeaderView, QMessageBox, QLabel, QComboBox
)
from PyQt6.QtGui import QPixmap, QImage, QPen, QBrush, QColor, QFont, QPainter
from PyQt6.QtCore import Qt, QRectF, QPointF

try:
    from rapidocr_onnxruntime import RapidOCR
    OCR_ENGINE = RapidOCR()
except Exception:
    OCR_ENGINE = None


def parse_metrology_text(raw_text: str):
    clean = " ".join(raw_text.replace("\n", " ").split())
    m_type, nominal, plus_tol, minus_tol, datum = "DIST", "", "", "", ""
    up = clean.upper()

    if "Ø" in clean or "⌀" in clean or "DIA" in up:
        m_type = "DIA"
    elif up.startswith("R") and re.search(r"R\s*\d", up):
        m_type = "RAD"
    elif "°" in clean:
        m_type = "ANG"
    elif any(k in up for k in ("POS", "⌖", "TRUE")):
        m_type = "POS"
    elif any(k in up for k in ("FLAT", "⏥")):
        m_type = "FLAT"
    elif any(k in up for k in ("PERP", "⟂")):
        m_type = "PERP"
    elif any(k in up for k in ("PAR", "∥")):
        m_type = "PAR"
    elif any(k in up for k in ("CONC", "◎")):
        m_type = "CONC"

    pm = re.search(r"(\d+(?:[.,]\d+)?)\s*[±]\s*(\d+(?:[.,]\d+)?)", clean)
    if pm:
        nominal = pm.group(1).replace(",", ".")
        plus_tol = minus_tol = pm.group(2).replace(",", ".")
    else:
        asym = re.search(r"(\d+(?:[.,]\d+)?).*?\+(\d+(?:[.,]\d+)?).*?-(\d+(?:[.,]\d+)?)", clean)
        if asym:
            nominal = asym.group(1).replace(",", ".")
            plus_tol = asym.group(2).replace(",", ".")
            minus_tol = asym.group(3).replace(",", ".")
        else:
            num = re.search(r"(\d+(?:[.,]\d+)?)", clean)
            if num:
                nominal = num.group(1).replace(",", ".")

    datums = re.findall(r"\b([A-Z])\b", clean)
    if datums:
        filtered = [d for d in datums if d not in ("R", "M", "L", "S", "P")]
        if filtered:
            datum = "-".join(dict.fromkeys(filtered))

    return clean, m_type, nominal, plus_tol, minus_tol, datum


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
        self.setWindowTitle("HBT-CMM | Teknik Resim Balonlama & Metroloji İstasyonu")
        self.resize(1450, 880)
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

        btn_del_sel = QPushButton("Seçili Satırı Sil")
        btn_del_sel.clicked.connect(self.delete_selected_row)

        btn_csv = QPushButton("CSV İndir (Kaydet)")
        btn_csv.setStyleSheet("background-color: #1e7e34; color: white; font-weight: bold; padding: 6px 12px;")
        btn_csv.clicked.connect(self.export_csv)

        btn_pdf = QPushButton("Balonlanmış PDF Kaydet")
        btn_pdf.setStyleSheet("background-color: #c82333; color: white; font-weight: bold; padding: 6px 12px;")
        btn_pdf.clicked.connect(self.export_pdf)

        info_lbl = QLabel("  Sol Tık Sürükle: Balonla | Tekerlek: Zoom | Sağ/Orta Tık: Kaydır")
        info_lbl.setStyleSheet("color: #444; font-style: italic;")

        for w in (btn_open, QLabel("Sayfa:"), self.page_combo, btn_undo, btn_del_sel, btn_csv, btn_pdf, info_lbl):
            toolbar.addWidget(w)
        toolbar.addStretch()
        main_layout.addLayout(toolbar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.view = DrawingGraphicsView(self)
        splitter.addWidget(self.view)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        lbl_table = QLabel("Balonlanan Ölçüler (Hücrelere çift tıklayarak düzenleyebilirsiniz)")
        lbl_table.setStyleSheet("font-weight: bold; padding: 4px;")
        right_layout.addWidget(lbl_table)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Balon", "Sayfa", "Ham Metin", "Tip", "Nominal", "+Tol", "-Tol", "Datum"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        for col, width in enumerate([55, 50, 140, 65, 75, 65, 65]):
            self.table.setColumnWidth(col, width)

        right_layout.addWidget(self.table)
        splitter.addWidget(right_panel)
        splitter.setSizes([920, 530])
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

        for b in self.balloons_by_page.get(self.current_page_idx, []):
            rect = b["rect"]
            box_item = QGraphicsRectItem(rect)
            box_item.setPen(QPen(QColor(220, 0, 0, 160), 1.5))
            self.view.scene.addItem(box_item)

            radius = 18
            cx = max(radius + 2, rect.left() - radius * 0.6)
            cy = max(radius + 2, rect.top() - radius * 0.6)
            ellipse = QGraphicsEllipseItem(cx - radius, cy - radius, radius * 2, radius * 2)
            ellipse.setBrush(QBrush(QColor(220, 0, 0)))
            ellipse.setPen(QPen(QColor(255, 255, 255), 2))
            self.view.scene.addItem(ellipse)

            text_item = QGraphicsTextItem(str(b["num"]))
            text_item.setDefaultTextColor(QColor(255, 255, 255))
            text_item.setFont(QFont("Arial", 11, QFont.Weight.Bold))
            t_rect = text_item.boundingRect()
            text_item.setPos(cx - t_rect.width() / 2, cy - t_rect.height() / 2)
            self.view.scene.addItem(text_item)

    def extract_text_from_rect(self, scene_rect: QRectF) -> str:
        page = self.pdf_doc.load_page(self.current_page_idx)
        pdf_rect = fitz.Rect(
            scene_rect.left() / self.scale_factor, scene_rect.top() / self.scale_factor,
            scene_rect.right() / self.scale_factor, scene_rect.bottom() / self.scale_factor,
        )
        vec_text = page.get_text("text", clip=pdf_rect).strip()
        if vec_text:
            return vec_text
        if OCR_ENGINE is not None:
            clip_pix = page.get_pixmap(dpi=350, clip=pdf_rect)
            img_arr = np.frombuffer(clip_pix.samples, dtype=np.uint8).reshape(clip_pix.height, clip_pix.width, clip_pix.n)
            if clip_pix.n == 4:
                img_arr = img_arr[:, :, :3]
            result, _ = OCR_ENGINE(img_arr)
            if result:
                return " ".join([line[1] for line in result])
        return ""

    def renumber_all_balloons(self):
        counter = 1
        for p_idx in sorted(self.balloons_by_page.keys()):
            for b in self.balloons_by_page[p_idx]:
                b["num"] = counter
                counter += 1

    def add_balloon_from_rect(self, scene_rect: QRectF):
        self.sync_table_to_data()
        clean, m_type, nominal, plus_tol, minus_tol, datum = parse_metrology_text(self.extract_text_from_rect(scene_rect))
        self.balloons_by_page[self.current_page_idx].append({
            "num": 0, "page": self.current_page_idx + 1, "rect": scene_rect,
            "raw": clean, "type": m_type, "nominal": nominal,
            "plus_tol": plus_tol, "minus_tol": minus_tol, "datum": datum,
        })
        self.renumber_all_balloons()
        self.redraw_scene()
        self.refresh_table()

    def sync_table_to_data(self):
        all_b = [b for p_idx in sorted(self.balloons_by_page.keys()) for b in self.balloons_by_page[p_idx]]
        if len(all_b) != self.table.rowCount():
            return
        keys = ["raw", "type", "nominal", "plus_tol", "minus_tol", "datum"]
        for r_idx, b in enumerate(all_b):
            for c_offset, k in enumerate(keys):
                item = self.table.item(r_idx, c_offset + 2)
                b[k] = item.text() if item else ""

    def refresh_table(self):
        self.table.setRowCount(0)
        for p_idx in sorted(self.balloons_by_page.keys()):
            for b in self.balloons_by_page[p_idx]:
                row = self.table.rowCount()
                self.table.insertRow(row)
                vals = [
                    str(b["num"]), str(b["page"]), b["raw"], b["type"],
                    b["nominal"], b["plus_tol"], b["minus_tol"], b["datum"]
                ]
                for col, val in enumerate(vals):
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
        target_num = int(self.table.item(row, 0).text())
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
                writer = csv.writer(f, delimiter=";")
                writer.writerow(["Balon_No", "Sayfa", "Ham_Metin", "Tip", "Nominal", "Ust_Tol", "Alt_Tol", "Datum"])
                for p_idx in sorted(self.balloons_by_page.keys()):
                    for b in self.balloons_by_page[p_idx]:
                        writer.writerow([
                            b["num"], b["page"], b["raw"], b["type"],
                            b["nominal"], b["plus_tol"], b["minus_tol"], b["datum"]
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
            for p_idx, balloons in self.balloons_by_page.items():
                page = out_doc.load_page(p_idx)
                for b in balloons:
                    s_rect = b["rect"]
                    pdf_rect = fitz.Rect(
                        s_rect.left() / self.scale_factor, s_rect.top() / self.scale_factor,
                        s_rect.right() / self.scale_factor, s_rect.bottom() / self.scale_factor,
                    )
                    page.draw_rect(pdf_rect, color=(0.85, 0, 0), width=0.8)
                    r = 9.0
                    cx = max(r + 2, pdf_rect.x0 - r * 0.6)
                    cy = max(r + 2, pdf_rect.y0 - r * 0.6)
                    page.draw_circle(fitz.Point(cx, cy), r, color=(1, 1, 1), fill=(0.85, 0, 0), width=0.8)
                    text_str = str(b["num"])
                    font_size = 9 if len(text_str) < 3 else 7
                    tw = fitz.get_text_length(text_str, fontname="helv", fontsize=font_size)
                    page.insert_text(fitz.Point(cx - tw / 2, cy + font_size * 0.35), text_str, fontname="helv", fontsize=font_size, color=(1, 1, 1))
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
