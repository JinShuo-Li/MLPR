"""Application palette and compact line icons."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF

from .preview import draw_corners


STYLE = '''
QMainWindow, QWidget#workspace { background: #151a21; color: #e6edf3; }
QWidget { color: #e6edf3; font-size: 13px; }
QLabel#fileInfo { color: #9aabb9; }
QLabel#sectionTitle { font-size: 15px; font-weight: 700; color: #edf3f7; }
QLabel#sectionCount { background: #253640; color: #85dce9; padding: 2px 8px; border-radius: 3px; }
QFrame#statusRule { background: #2a3541; border: 0; }
QFrame#panel { background: #10161d; border: 1px solid #303b46; border-radius: 5px; }
QWidget#panelHeader, QWidget#previewTools { background: #1a222c; }
QWidget#panelHeader { border-bottom: 1px solid #2a3541; }
QWidget#previewTools { border-top: 1px solid #2a3541; }
QWidget#canvas { background: #0d1117; }
QWidget#resultBody { background: #11171e; }
QLabel#emptyTitle { color: #e1eaf2; font-size: 19px; font-weight: 600; }
QLabel#emptyCopy { color: #91a4b4; }
QLabel#plateText { color: #f0f7fc; font-weight: 700; font-size: 23px; }
QLabel#plateMeta { color: #a3b4c3; font-size: 12px; }
QLabel#plateScore { color: #81ddaf; font-size: 12px; }
QLabel#plateIndex { font-family: Consolas; font-size: 12px; color: #7cdae8; background: #203540; border-radius: 3px; }
QLabel#plateCrop { background: #0b1017; border: 1px solid #344450; border-radius: 3px; color: #eac283; }
QListWidget { background: #11171e; border: 0; outline: 0; }
QListWidget::item { background: #151e27; border-bottom: 1px solid #29343e; border-left: 2px solid transparent; }
QListWidget::item:hover { background: #1c2a36; }
QListWidget::item:selected { background: #203443; border-left-color: #6bdbea; }
QSplitter::handle:horizontal { background: #151a21; width: 12px; }
QSplitter::handle:horizontal:hover { background: #223240; }
QPushButton { background: #222c36; border: 1px solid #394a58; border-radius: 4px; padding: 6px 13px; }
QPushButton:hover { background: #2c3b48; border-color: #587282; }
QPushButton:pressed { background: #17242f; }
QPushButton:focus { border-color: #77dbe7; }
QPushButton:disabled { color: #657681; background: #1b232c; border-color: #293640; }
QPushButton#primary { background: #6ad9e9; color: #0b242c; border-color: #6ad9e9; font-weight: 700; }
QPushButton#primary:hover { background: #91e9f4; border-color: #91e9f4; }
QPushButton#primary:focus { border-color: #d0f7fd; }
QPushButton#primary:pressed { background: #4dbbce; }
QPushButton#primary:disabled { background: #294250; color: #91a8b5; border-color: #314d5b; }
QPushButton#clearButton { background: transparent; border-color: transparent; color: #b8c6d2; }
QPushButton#clearButton:hover { background: #293641; }
QPushButton#clearButton:disabled { color: #62737f; }
QFrame#segments { background: #101720; border: 1px solid #32414f; border-radius: 4px; }
QPushButton#segment { background: transparent; border: 1px solid transparent; padding: 2px 10px; color: #9eafbd; }
QPushButton#segment:checked { background: #253b48; border-color: #355966; color: #a4f0f8; }
QPushButton#segment:hover:!checked { background: #22303b; }
QPushButton#segment:focus { border-color: #6fc9d8; }
QPushButton#segment:disabled:!checked { color: #667782; }
QPushButton#zoom { border-color: transparent; background: transparent; padding: 2px 8px; }
QPushButton#zoom:hover { background: #2b3946; }
QPushButton#zoom:disabled { color: #62737f; }
QLabel#zoomText { font-family: Consolas; color: #d0e3ee; }
QLabel#statusText { color: #a7bac9; }
QLabel#statusText[tone="success"] { color: #83e3af; }
QLabel#statusText[tone="warning"] { color: #ffd094; }
QLabel#statusText[tone="busy"] { color: #8ceaf4; }
QScrollBar:vertical { width: 10px; background: #11171e; margin: 1px; }
QScrollBar::handle:vertical { background: #40515f; min-height: 30px; border-radius: 3px; }
QScrollBar::handle:vertical:hover, QScrollBar::handle:vertical:pressed { background: #587282; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0px; }
QMenu { background: #222c36; color: #e6edf3; border: 1px solid #394a58; padding: 4px; }
QMenu::item { padding: 6px 22px; }
QMenu::item:selected { background: #2c3b48; }
QMenu::item:disabled { color: #657681; }
QToolTip { background: #253440; color: #eef5fb; border: 1px solid #465766; padding: 5px; }
'''


def glyph(kind, color='#83deea', size=18):
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 24, size / 24)
    pen = QPen(QColor(color), 1.6)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    if kind in {'image', 'results'}:
        draw_corners(painter, QRectF(3.5, 3.5, 17, 17), 4)
        if kind == 'image':
            painter.drawEllipse(QPointF(14.8, 9), 1.3, 1.3)
            painter.drawLine(QPointF(7, 16), QPointF(11, 11))
            painter.drawLine(QPointF(11, 11), QPointF(16.5, 16))
        else:
            painter.drawLine(QPointF(8, 9), QPointF(16, 9))
            painter.drawLine(QPointF(8, 14), QPointF(14, 14))
    elif kind == 'open':
        painter.drawLine(QPointF(3, 18), QPointF(3, 6))
        painter.drawLine(QPointF(3, 6), QPointF(9, 6))
        painter.drawLine(QPointF(9, 6), QPointF(11, 8))
        painter.drawLine(QPointF(11, 8), QPointF(20, 8))
        painter.drawLine(QPointF(20, 8), QPointF(20, 10))
        painter.drawLine(QPointF(3, 18), QPointF(6.5, 11))
        painter.drawLine(QPointF(6.5, 11), QPointF(22, 11))
        painter.drawLine(QPointF(22, 11), QPointF(18.5, 18))
        painter.drawLine(QPointF(18.5, 18), QPointF(3, 18))
    elif kind == 'run':
        painter.drawLine(QPointF(8, 4), QPointF(19, 12))
        painter.drawLine(QPointF(19, 12), QPointF(8, 20))
        painter.drawLine(QPointF(8, 20), QPointF(8, 4))
    elif kind in {'clear', 'close'}:
        painter.drawLine(QPointF(7, 7), QPointF(17, 17))
        painter.drawLine(QPointF(7, 17), QPointF(17, 7))
    elif kind == 'settings':
        for y in (6, 12, 18):
            painter.drawLine(QPointF(4, y), QPointF(20, y))
        painter.setBrush(QColor('#151a21'))
        for x, y in ((9, 6), (15, 12), (10, 18)):
            painter.drawEllipse(QPointF(x, y), 2, 2)
    elif kind == 'copy':
        painter.drawPolyline(QPolygonF([QPointF(7, 16), QPointF(4, 16), QPointF(4, 4),
                                        QPointF(15, 4), QPointF(15, 7)]))
        painter.drawRoundedRect(QRectF(8, 8, 11, 12), 1, 1)
    elif kind == 'save':
        painter.drawPolyline(QPolygonF([QPointF(4, 4), QPointF(17, 4), QPointF(20, 7), QPointF(20, 20),
                                        QPointF(4, 20), QPointF(4, 4)]))
        painter.drawRect(QRectF(8, 12, 8, 8))
        painter.drawLine(QPointF(9, 4), QPointF(9, 8))
    elif kind == 'minimize':
        painter.drawLine(QPointF(6, 15), QPointF(18, 15))
    elif kind == 'maximize':
        painter.drawRect(QRectF(6, 6, 12, 12))
    elif kind == 'restore':
        painter.drawPolyline(QPolygonF([QPointF(9, 8), QPointF(9, 5), QPointF(19, 5),
                                        QPointF(19, 15), QPointF(16, 15)]))
        painter.drawRect(QRectF(5, 9, 10, 10))
    painter.end()
    return pixmap


def icon(kind, color='#83deea'):
    return QIcon(glyph(kind, color))
