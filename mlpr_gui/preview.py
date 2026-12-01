"""Image navigation, scanning and target marks in source-image coordinates."""

from math import cos, pi

from PySide6.QtCore import QElapsedTimer, QLineF, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QFrame, QGraphicsScene, QGraphicsView


SWEEP_MS = 780
RETURN_MS = 300
LOCK_MS = 235


def image_pixmap(array, image_format):
    height, width = array.shape[:2]
    image = QImage(array.data, width, height, array.strides[0], image_format)
    return QPixmap.fromImage(image.copy())


def draw_corners(painter, rect, length):
    left, top, right, bottom = rect.left(), rect.top(), rect.right(), rect.bottom()
    for x, y, dx, dy in ((left, top, 1, 1), (right, top, -1, 1),
                         (right, bottom, -1, -1), (left, bottom, 1, -1)):
        painter.drawPolyline(QPolygonF([QPointF(x + dx * length, y), QPointF(x, y),
                                        QPointF(x, y + dy * length)]))


class ImagePreview(QGraphicsView):
    files_dropped = Signal(object)
    plate_clicked = Signal(int)
    zoom_changed = Signal(float)
    scan_pose_changed = Signal(float, bool)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setBackgroundBrush(QColor('#0d1117'))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTransformationAnchor(self.ViewportAnchor.AnchorViewCenter)
        self.setResizeAnchor(self.ViewportAnchor.AnchorViewCenter)
        self.setAcceptDrops(True)
        self.image_rect = QRectF()
        self.marks = []
        self.selected = -1
        self.detection_visible = False
        self.fitted = True
        self.fit_scale = 1.0
        self.press_position = None
        self.scan_clock = QElapsedTimer()
        self.scan_progress = None
        self.scan_timer = QTimer(self, interval=25)
        self.scan_timer.timeout.connect(self._advance_scan)
        self.lock_clock = QElapsedTimer()
        self.lock_timer = QTimer(self, interval=16)
        self.lock_timer.timeout.connect(self._advance_lock)

    def set_image(self, source):
        self.scene().clear()
        self.set_predictions([])
        self.image_rect = QRectF()
        if source is None:
            self.resetTransform()
            self.setSceneRect(QRectF())
            self.setDragMode(self.DragMode.NoDrag)
            self.viewport().update()
            return
        pixmap = image_pixmap(source.bgr, QImage.Format.Format_BGR888)
        item = self.scene().addPixmap(pixmap)
        item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.image_rect = QRectF(pixmap.rect())
        margin = max(self.image_rect.width(), self.image_rect.height()) * .025
        self.setSceneRect(self.image_rect.adjusted(-margin, -margin, margin, margin))
        self.setDragMode(self.DragMode.ScrollHandDrag)
        self.fit_image()

    def set_predictions(self, plates):
        self.lock_timer.stop()
        self.marks = []
        for plate in plates:
            prediction = plate.prediction
            x1, y1, x2, y2 = prediction['bbox_xyxy']
            quad = QPolygonF([QPointF(x, y) for x, y in prediction['quad']])
            self.marks.append((QRectF(QPointF(x1, y1), QPointF(x2, y2)), quad))
        if self.detection_visible:
            self._start_lock()
        self.select_plate(-1)

    def select_plate(self, index):
        self.selected = index
        self.viewport().update()

    def show_detection(self, enabled):
        if enabled == self.detection_visible:
            return
        self.detection_visible = enabled
        if enabled:
            self._start_lock()
        else:
            self.lock_timer.stop()
        self.viewport().update()

    def fit_image(self):
        if self.image_rect.isEmpty():
            return
        self.resetTransform()
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.fit_scale = self.transform().m11()
        self.fitted = True
        self.zoom_changed.emit(self.fit_scale)

    def zoom_by(self, factor):
        if self.image_rect.isEmpty():
            return
        before = self.transform().m11()
        after = min(max(self.fit_scale * .55, before * factor), max(self.fit_scale * 10, 2.0))
        self.scale(after / before, after / before)
        self.fitted = False
        self.zoom_changed.emit(after)

    def set_scanning(self, enabled):
        if enabled and not self.image_rect.isEmpty():
            self.scan_clock.start()
            self.scan_timer.start()
            self._advance_scan()
        else:
            self.scan_timer.stop()
            self.scan_progress = None
            self.scan_pose_changed.emit(0.0, False)
        self.viewport().update()

    def _advance_scan(self):
        elapsed = self.scan_clock.elapsed()
        within_cycle = elapsed % (SWEEP_MS + RETURN_MS)
        if within_cycle < SWEEP_MS:
            self.scan_progress = within_cycle / SWEEP_MS
            pose = -cos(pi * self.scan_progress)
        else:
            self.scan_progress = None
            pose = cos(pi * (within_cycle - SWEEP_MS) / RETURN_MS)
        self.scan_pose_changed.emit(pose * min(elapsed / 130, 1.0), True)
        self.viewport().update()

    def _start_lock(self):
        if self.marks:
            self.lock_clock.start()
            self.lock_timer.start()

    def _advance_lock(self):
        if self.lock_clock.elapsed() >= LOCK_MS:
            self.lock_timer.stop()
        self.viewport().update()

    def _lock_remaining(self):
        if not self.lock_timer.isActive():
            return 0.0
        return max(0.0, 1.0 - self.lock_clock.elapsed() / LOCK_MS) ** 3

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fitted:
            self.fit_image()

    def wheelEvent(self, event):
        if self.image_rect.isEmpty() or not event.angleDelta().y():
            super().wheelEvent(event)
            return
        self.setTransformationAnchor(self.ViewportAnchor.AnchorUnderMouse)
        self.zoom_by(1.18 ** (event.angleDelta().y() / 120))
        self.setTransformationAnchor(self.ViewportAnchor.AnchorViewCenter)
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.press_position = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() != Qt.MouseButton.LeftButton or self.press_position is None:
            return
        moved = (event.position() - self.press_position).manhattanLength()
        self.press_position = None
        if not self.detection_visible or moved > 5:
            return
        scene_point = self.mapToScene(event.position().toPoint())
        hits = [index for index, (rect, quad) in enumerate(self.marks)
                if quad.containsPoint(scene_point, Qt.FillRule.OddEvenFill) or rect.contains(scene_point)]
        if hits:
            self.plate_clicked.emit(min(hits, key=lambda index: self.marks[index][0].width()
                                       * self.marks[index][0].height()))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            self.files_dropped.emit(event.mimeData().urls())
            event.acceptProposedAction()

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if self.image_rect.isEmpty():
            return
        painter.save()
        painter.setClipRect(self.image_rect, Qt.ClipOperation.IntersectClip)
        scale = self.transform().m11()
        if self.scan_progress is not None:
            self._draw_sweep(painter, scale)
        if self.detection_visible:
            self._draw_marks(painter, scale, self._lock_remaining(), self.selected)
        painter.restore()

    def detection_image(self):
        """Render the unscaled source and settled marks without viewport decorations."""
        image = QImage(self.image_rect.size().toSize(), QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.black)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.scene().render(painter, QRectF(image.rect()), self.image_rect)
        painter.setClipRect(self.image_rect)
        self._draw_marks(painter, 1.0, 0.0, -1)
        painter.end()
        return image

    def _draw_marks(self, painter, scale, remaining, selected):
        for index in range(len(self.marks)):
            if index != selected:
                self._draw_mark(painter, index, scale, remaining, False)
        if 0 <= selected < len(self.marks):
            self._draw_mark(painter, selected, scale, remaining, True)

    def _draw_sweep(self, painter, scale):
        image = self.image_rect
        progress = self.scan_progress
        opacity = min(progress * 12, (1 - progress) * 12, 1.0)
        x = image.left() + image.width() * progress
        edge = 9 / scale
        glow = QLinearGradient(x - edge, 0, x + edge, 0)
        glow.setColorAt(0, QColor(100, 222, 246, 0))
        glow.setColorAt(.5, QColor(100, 222, 246, round(55 * opacity)))
        glow.setColorAt(1, QColor(100, 222, 246, 0))
        painter.fillRect(QRectF(x - edge, image.top(), 2 * edge, image.height()), glow)
        line = QPen(QColor(158, 237, 255, round(212 * opacity)), 1.1)
        line.setCosmetic(True)
        painter.setPen(line)
        painter.drawLine(QLineF(x, image.top(), x, image.bottom()))

    def _draw_mark(self, painter, index, scale, remaining, selected):
        bounds, quad = self.marks[index]
        grow_x = min(16 / scale, max(5 / scale, bounds.width() * .20)) * remaining
        grow_y = min(13 / scale, max(5 / scale, bounds.height() * .48)) * remaining
        frame = bounds.adjusted(-grow_x, -grow_y, grow_x, grow_y)
        color = QColor('#b4f8ff' if selected else '#71e8ff')
        width = 3.5 if selected else 2.85
        shadow = QPen(QColor(9, 20, 27, 225), width + 1.9)
        shadow.setCosmetic(True)
        pen = QPen(color, width)
        pen.setCosmetic(True)
        frame = frame.adjusted(-2 / scale, -2 / scale, 2 / scale, 2 / scale)
        arm = min(16 / scale, frame.width() * .35, frame.height() * .42)
        # Clip the bold work to the outside of the predicted plate so it stays legible.
        exterior = QPainterPath()
        exterior.addRect(self.image_rect)
        exterior.addPolygon(quad)
        painter.save()
        painter.setClipPath(exterior, Qt.ClipOperation.IntersectClip)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(shadow)
        draw_corners(painter, frame, arm)
        glow = QColor(color)
        glow.setAlpha(106 if selected else 78)
        edge = QPen(glow, 1.2)
        edge.setCosmetic(True)
        painter.setPen(edge)
        offset = 3 / scale
        draw_corners(painter, frame.adjusted(-offset, -offset, offset, offset), arm * .68)

        geometry_color = QColor(color)
        geometry_color.setAlpha(round((238 if selected else 204) * (1 - remaining)))
        outline_shadow = QPen(QColor(9, 20, 27, round(182 * (1 - remaining))), 5.2)
        outline_shadow.setCosmetic(True)
        painter.setPen(outline_shadow)
        painter.drawPolygon(quad)
        line = QPen(geometry_color, 3.4 if selected else 2.75)
        line.setCosmetic(True)
        painter.setPen(line)
        painter.drawPolygon(quad)
        painter.setPen(pen)
        draw_corners(painter, frame, arm)
        ticks = QPen(color, 1.35)
        ticks.setCosmetic(True)
        painter.setPen(ticks)
        for x, y, dx, dy in ((frame.center().x(), frame.top(), 0, -1),
                             (frame.center().x(), frame.bottom(), 0, 1),
                             (frame.left(), frame.center().y(), -1, 0),
                             (frame.right(), frame.center().y(), 1, 0)):
            painter.drawLine(QLineF(x + 2 * dx / scale, y + 2 * dy / scale,
                                    x + 7 * dx / scale, y + 7 * dy / scale))
        if frame.width() * scale > 36:
            ticks.setColor(geometry_color)
            painter.setPen(ticks)
            for x in (frame.left() + frame.width() * .34, frame.right() - frame.width() * .34):
                painter.drawLine(QLineF(x, frame.top() - 2 / scale, x, frame.top() - 4.5 / scale))
                painter.drawLine(QLineF(x, frame.bottom() + 2 / scale, x, frame.bottom() + 4.5 / scale))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(geometry_color)
        for point in quad:
            painter.drawEllipse(point, 1.65 / scale, 1.65 / scale)
        painter.restore()

        tag_width = 25 / scale
        tag_height = 17 / scale
        left = min(max(0.0, frame.left()), max(0.0, self.image_rect.right() - tag_width))
        top = frame.top() - tag_height - 6 / scale
        if top < 0:
            top = frame.bottom() + 6 / scale
        tag = QRectF(left, top, tag_width, tag_height)
        painter.fillRect(tag, color if selected else QColor('#153034'))
        painter.setPen(QColor('#102126') if selected else color)
        font = QFont('Consolas')
        font.setPixelSize(max(1, round(11 / scale)))
        painter.setFont(font)
        painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, f'{index + 1:02}')
