"""Desktop interface for the SASL translator.

One window, two modes:
    Read signs    live camera on the left, recognised words collect in a chat on the right
    Type to sign  type a message in the chat, the 3D fingerspelling plays in the middle

Recognition uses motion.py and speller.py, and playback uses display.py and gltf.py.

    pip install -r requirements.txt
    python app.py

Keys
    Tab     switch mode
    Space   end the current word (read mode)
    C       clear the current word (read mode)
    Esc     stop playback (type mode)
"""

import html
import queue
import sys
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, QRegularExpression, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QImage, QKeySequence, QPainter, QPainterPath,
                           QPen, QRegularExpressionValidator, QShortcut)
from PySide6.QtWidgets import (QApplication, QButtonGroup, QComboBox, QFrame, QHBoxLayout,
                               QLabel, QLineEdit, QMainWindow, QPushButton, QScrollArea,
                               QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)

import config
import display
import motion
from speller import Speller


BACKGROUND, PANEL, CARD, BORDER = "#0e1014", "#161920", "#1f232c", "#272c37"
TEXT, MUTED, ACCENT, GOOD, BAD = "#e8eaf0", "#8b91a1", "#5b8cff", "#3ddc97", "#ff6b6b"

STYLE = f"""
QMainWindow, #root {{ background: {BACKGROUND}; }}
QWidget {{ color: {TEXT}; font-family: "Segoe UI", "Inter", sans-serif; font-size: 14px; }}
QLabel {{ background: transparent; }}
#title {{ font-size: 19px; font-weight: 700; }}
#subtitle, #muted {{ color: {MUTED}; font-size: 13px; }}
#panel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 18px; }}
#panelTitle {{ font-size: 15px; font-weight: 700; }}
#segment {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; }}
#segment QPushButton {{ background: transparent; border: none; border-radius: 9px;
    padding: 8px 20px; color: {MUTED}; font-weight: 600; }}
#segment QPushButton:hover {{ color: {TEXT}; }}
#segment QPushButton:checked {{ background: {ACCENT}; color: white; }}
QPushButton {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px;
    padding: 8px 14px; font-weight: 600; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton#primary {{ background: {ACCENT}; border: none; color: white; padding: 10px 18px; }}
QPushButton#primary:hover {{ background: #7aa2ff; }}
QPushButton#ghost {{ background: transparent; border: none; color: {MUTED}; padding: 4px 8px; }}
QPushButton#ghost:hover {{ color: {TEXT}; }}
QLineEdit {{ background: {BACKGROUND}; border: 1px solid {BORDER}; border-radius: 12px;
    padding: 10px 14px; font-size: 15px; selection-background-color: {ACCENT}; }}
QLineEdit:focus {{ border-color: {ACCENT}; }}
QComboBox {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; padding: 6px 10px; }}
QComboBox QAbstractItemView {{ background: {CARD}; border: 1px solid {BORDER};
    selection-background-color: {ACCENT}; }}
#chatScroll, #chatContent {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 4px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
#bubbleSigned {{ background: {CARD}; border-radius: 14px; }}
#bubbleTyped {{ background: {ACCENT}; border-radius: 14px; }}
#bubbleLive {{ background: transparent; border: 1px dashed #3a4150; border-radius: 14px; }}
#bubbleText {{ font-size: 18px; font-weight: 700; letter-spacing: 2px; }}
#bubbleMeta {{ color: {MUTED}; font-size: 11px; }}
#bubbleTyped #bubbleMeta {{ color: #dfe7ff; }}
"""


def to_qimage(image):
    """Convert an OpenCV BGR/BGRA/grey image to a QImage that owns its memory."""
    if image.ndim == 2:
        image, fmt = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), QImage.Format_RGB888
    elif image.shape[2] == 4:
        image, fmt = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA), QImage.Format_RGBA8888
    else:
        image, fmt = cv2.cvtColor(image, cv2.COLOR_BGR2RGB), QImage.Format_RGB888
    image = np.ascontiguousarray(image)
    height, width = image.shape[:2]
    return QImage(image.data, width, height, image.strides[0], fmt).copy()


def fit(image_size, area, padding=0):
    """Largest rectangle with the image's aspect ratio that fits inside area."""
    area = area.adjusted(padding, padding, -padding, -padding)
    scale = min(area.width() / image_size.width(), area.height() / image_size.height())
    width, height = image_size.width() * scale, image_size.height() * scale
    return QRectF(area.x() + (area.width() - width) / 2,
                  area.y() + (area.height() - height) / 2, width, height), scale


# ---------------------------------------------------------------------------
# Camera and recognition, on a background thread so the window never freezes
# ---------------------------------------------------------------------------

class Recogniser:
    def __init__(self):
        from ultralytics import YOLO
        if not config.MODEL_PATH.exists():
            raise FileNotFoundError(f"Missing {config.MODEL_PATH}. Run prepare.py and train.py first.")
        
        self.model = YOLO(str(config.MODEL_PATH))
        self.history = deque(maxlen=max(1, config.SMOOTHING))
        self.reset()

    def reset(self):
        self.history.clear()
        self.sign, self.confidence, self.spread = "", 0.0, 0.0

    def predict(self, frames):
        grid = motion.make(list(frames))
        self.spread = motion.spread(grid)
        result = self.model.predict(grid, imgsz=config.IMGSZ, verbose=False)[0]
        
        
        probabilities = result.probs.data.tolist()

        class_scores = {}
        for i in range(len(probabilities)):
            class_name = result.names[i]
            score = float(probabilities[i])
            class_scores[class_name] = score

        self.history.append(class_scores)


        average = {}
        latest_scores = self.history[-1]
        number_of_frames = len(self.history)

        for name in latest_scores:
            total = 0
            for scores in self.history:
                total = total + scores.get(name, 0)
            average[name] = total / number_of_frames    



        self.sign = max(average, key=average.get)
        self.confidence = average[self.sign]

    def signing(self):
        if self.confidence < config.CONFIDENCE_THRESHOLD or self.sign == config.BLANK_SIGN:
            return None
        return self.sign

    def label(self):
        if self.confidence < config.CONFIDENCE_THRESHOLD:
            return "?"
        return "-" if self.sign == config.BLANK_SIGN else self.sign


class CameraWorker(QThread):
    """Runs the same loop as app.main() in watch mode and reports through signals."""

    ready = Signal()
    frame = Signal(QImage, object)
    letter = Signal(str)
    word = Signal(str)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.running = True
        self.paused = False
        self.commands = queue.SimpleQueue()

    def send(self, command):
        self.commands.put(command)

    def take_word(self, spelling):
        word = spelling.take_word()
        if word:
            self.word.emit(word)

    def run(self):
        try:
            recogniser = Recogniser()
        except Exception as error:  # missing model, or ultralytics not installed
            self.failed.emit(str(error))
            return

        camera = cv2.VideoCapture(config.CAMERA_INDEX)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not camera.isOpened():
            camera.release()
            self.failed.emit(f"Cannot open camera {config.CAMERA_INDEX}. Is another program using it?")
            return

        spelling = Speller()
        length = max(int(config.MOTION_SECONDS * 25), config.GRID ** 2)
        frames = deque(maxlen=length)
        count = 0
        self.ready.emit()

        try:
            while self.running:
                while not self.commands.empty():
                    command = self.commands.get()
                    if command == "end_word":
                        spelling.end_word()
                        self.take_word(spelling)
                    elif command == "clear":
                        spelling.clear()
                        recogniser.reset()
                    elif command == "reset":
                        recogniser.reset()
                        frames.clear()

                if self.paused:
                    self.msleep(30)
                    continue

                ok, frame = camera.read()
                if not ok:
                    self.failed.emit("The camera stopped sending frames.")
                    break
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                size = min(config.ROI_SIZE, width, height)
                x, y = (width - size) // 2, (height - size) // 2
                frames.append(frame[y:y + size, x:x + size].copy())
                count += 1
                ready = len(frames) == length

                if ready and count % max(1, config.PREDICT_EVERY) == 0:
                    recogniser.predict(frames)
                    letter = spelling.feed(recogniser.signing(), recogniser.confidence)
                    if letter:
                        self.letter.emit(letter)
                    self.take_word(spelling)

                self.frame.emit(to_qimage(frame), {
                    "ready": ready,
                    "fill": len(frames) / length,
                    "label": recogniser.label() if ready else "",
                    "signing": ready and recogniser.signing() is not None,
                    "confidence": recogniser.confidence,
                    "spread": recogniser.spread,
                    "progress": spelling.progress() or 0.0,
                    "word": spelling.word,
                })
        finally:
            camera.release()


# ---------------------------------------------------------------------------
# Read mode: camera view with the region box and live prediction drawn over it
# ---------------------------------------------------------------------------

class CameraView(QWidget):
    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(480, 360)
        self.image = None
        self.status = {}
        self.message = "Loading model…"
        self.flash = ("", 0.0)

    def show_frame(self, image, status):
        self.image, self.status = image, status
        self.update()

    def show_message(self, message):
        self.image, self.message = None, message
        self.update()

    def flash_letter(self, letter):
        self.flash = (letter, time.monotonic())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        area = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(area, 14, 14)
        painter.setClipPath(clip)
        painter.fillRect(area, QColor(BACKGROUND))

        if self.image is None:
            painter.setPen(QColor(MUTED))
            painter.setFont(QFont("Segoe UI", 13))
            painter.drawText(area.adjusted(40, 0, -40, 0), Qt.AlignCenter | Qt.TextWordWrap, self.message)
            return

        target, scale = fit(self.image.size(), area)
        painter.drawImage(target, self.image)

        # The square region the model looks at, same maths as app.py.
        width, height = self.image.width(), self.image.height()
        size = min(config.ROI_SIZE, width, height)
        roi = QRectF(target.x() + (width - size) // 2 * scale,
                     target.y() + (height - size) // 2 * scale, size * scale, size * scale)

        outside = QPainterPath()
        outside.addRect(target)
        inside = QPainterPath()
        inside.addRoundedRect(roi, 16, 16)
        painter.fillPath(outside.subtracted(inside), QColor(0, 0, 0, 120))

        status = self.status
        colour = QColor(GOOD if status.get("signing") else "#ffffff")
        painter.setPen(QPen(colour, 4, Qt.SolidLine, Qt.RoundCap))
        arm = roi.width() * 0.12
        for cx, cy, dx, dy in ((roi.left(), roi.top(), 1, 1), (roi.right(), roi.top(), -1, 1),
                               (roi.left(), roi.bottom(), 1, -1), (roi.right(), roi.bottom(), -1, -1)):
            painter.drawLine(QPointF(cx, cy + dy * 2), QPointF(cx + dx * arm, cy + dy * 2))
            painter.drawLine(QPointF(cx + dx * 2, cy), QPointF(cx + dx * 2, cy + dy * arm))

        # Prediction pill in the top left of the box.
        if not status.get("ready"):
            text = f"Filling window…  {int(status.get('fill', 0) * 100)}%"
        elif status.get("label") == "?":
            text = "?   unsure"
        elif status.get("label") == "-":
            text = "No sign"
        else:
            text = f"{status.get('label')}   {status.get('confidence', 0) * 100:.0f}%"
        painter.setFont(QFont("Segoe UI", 13, QFont.Bold))
        pill = painter.fontMetrics().boundingRect(text).adjusted(-14, -8, 14, 8)
        pill.moveTopLeft(QPoint(int(roi.left()) + 14, int(roi.top()) + 14))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(14, 16, 20, 200))
        painter.drawRoundedRect(pill, pill.height() / 2, pill.height() / 2)
        painter.setPen(colour)
        painter.drawText(pill, Qt.AlignCenter, text)

        # Hold progress: how close the current sign is to being accepted.
        progress = max(0.0, min(1.0, status.get("progress", 0)))
        track = QRectF(roi.left() + 16, roi.bottom() - 22, roi.width() - 32, 6)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(255, 255, 255, 40))
        painter.drawRoundedRect(track, 3, 3)
        if progress:
            painter.setBrush(QColor(GOOD))
            painter.drawRoundedRect(QRectF(track.x(), track.y(), track.width() * progress, 6), 3, 3)

        # A short pop of the letter that was just accepted.
        letter, started = self.flash
        elapsed = time.monotonic() - started
        if letter and elapsed < 0.7:
            fade = 1 - elapsed / 0.7
            flash = QColor(GOOD)
            flash.setAlphaF(fade)
            painter.setPen(flash)
            painter.setFont(QFont("Segoe UI", int(roi.height() * (0.32 + 0.08 * (1 - fade))), QFont.Black))
            painter.drawText(roi, Qt.AlignCenter, letter)


# ---------------------------------------------------------------------------
# Type mode: the stage that plays display.load_letter() frames
# ---------------------------------------------------------------------------

class SignStage(QWidget):
    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(480, 360)
        self.image, self.letter, self.note = None, "", ""
        self.idle()

    def idle(self):
        models = sorted(path.stem for path in config.ASSETS_DIR.glob("*.glb"))
        self.image, self.letter = None, ""
        self.note = ("Type a message in the chat and press Enter\n\n"
                     + ("3D models: " + "  ".join(models) if models else "No 3D models found in "
                        + str(config.ASSETS_DIR)))
        self.update()

    def present(self, letter, image=None, note=""):
        self.letter, self.image, self.note = letter, image, note
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        area = QRectF(self.rect())
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(BACKGROUND))
        painter.drawRoundedRect(area, 14, 14)

        if self.image is not None:
            target, _ = fit(self.image.size(), area, 24)
            painter.drawImage(target, self.image)
        if self.note:
            painter.setPen(QColor(MUTED))
            painter.setFont(QFont("Segoe UI", 13))
            painter.drawText(area.adjusted(40, 0, -40, 0), Qt.AlignCenter | Qt.TextWordWrap, self.note)
        if self.letter:
            badge = QRectF(area.left() + 20, area.top() + 20, 64, 64)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(ACCENT))
            painter.drawRoundedRect(badge, 16, 16)
            painter.setPen(QColor("white"))
            painter.setFont(QFont("Segoe UI", 28, QFont.Bold))
            painter.drawText(badge, Qt.AlignCenter, self.letter)


class SignPage(QFrame):
    """Plays a message letter by letter with the same timing rules as app.sign_back()."""

    finished = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.cache = {}
        self.text, self.position, self.frames, self.index = "", -1, [], 0

        self.heading = QLabel("Type to sign")
        self.heading.setObjectName("panelTitle")
        self.speed = QComboBox()
        for label, value in (("0.5×", 0.5), ("1×", 1.0), ("1.5×", 1.5), ("2×", 2.0)):
            self.speed.addItem(label, value)
        self.speed.setCurrentIndex(1)
        self.replay_button = QPushButton("↻  Replay")
        self.stop_button = QPushButton("■  Stop")
        self.replay_button.clicked.connect(lambda: self.text and self.play(self.text))
        self.stop_button.clicked.connect(self.stop)

        header = QHBoxLayout()
        header.addWidget(self.heading)
        header.addStretch()
        header.addWidget(QLabel("Speed", objectName="muted"))
        header.addWidget(self.speed)
        header.addWidget(self.replay_button)
        header.addWidget(self.stop_button)

        self.stage = SignStage()
        self.track = QLabel()
        self.track.setAlignment(Qt.AlignCenter)
        self.track.setMinimumHeight(44)
        self.track.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        layout.addLayout(header)
        layout.addWidget(self.stage, 1)
        layout.addWidget(self.track)

        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self.next_frame)
        self.gap_timer = QTimer(self)
        self.gap_timer.setSingleShot(True)
        self.gap_timer.timeout.connect(self.next_letter)
        self.update_buttons()

    def factor(self):
        return self.speed.currentData()

    def pictures(self, letter):
        if letter not in self.cache:
            try:
                rendered = display.load_letter(letter) or []
            except Exception as error:
                print(f"display.load_letter({letter!r}) failed:", error)
                rendered = []
            self.cache[letter] = [to_qimage(picture) for picture in rendered]
        return self.cache[letter]

    def play(self, text):
        self.stop()
        self.text, self.position = text.upper(), -1
        self.heading.setText(f"Signing “{text}”")
        self.update_buttons(playing=True)
        self.next_letter()

    def stop(self):
        playing = self.frame_timer.isActive() or self.gap_timer.isActive()
        self.frame_timer.stop()
        self.gap_timer.stop()
        if playing:
            self.heading.setText("Stopped")
        self.update_buttons()

    def next_letter(self):
        self.position += 1
        self.render_track()
        if self.position >= len(self.text):
            self.heading.setText(f"Signed “{self.text.title()}”  ·  click a message to replay")
            self.stage.present("", self.stage.image)
            self.update_buttons()
            self.finished.emit()
            return

        letter = self.text[self.position]
        if letter == " ":
            self.stage.present("", None, "")
            self.gap_timer.start(int(config.LETTER_PAUSE * 2000 / self.factor()))
            return
        if not letter.isalpha():
            self.next_letter()
            return

        self.frames = self.pictures(letter) or [None]
        self.index = 0
        self.next_frame()
        self.frame_timer.start(max(1, int(1000 / (config.PLAYBACK_FPS * self.factor()))))

    def next_frame(self):
        if self.index >= len(self.frames):
            self.frame_timer.stop()
            self.gap_timer.start(int(config.LETTER_PAUSE * 1000 / self.factor()))
            return
        letter, image = self.text[self.position], self.frames[self.index]
        self.stage.present(letter, image, "" if image is not None else f"No 3D model for {letter}")
        self.index += 1

    def render_track(self):
        parts = []
        for i, letter in enumerate(self.text):
            if letter == " ":
                parts.append("&nbsp;&nbsp;&nbsp;")
                continue
            if i == self.position:
                style = f"color:{ACCENT}; font-weight:800; font-size:28px"
            elif i < self.position:
                style = f"color:{TEXT}; font-weight:600"
            else:
                style = f"color:#4a5060; font-weight:600"
            parts.append(f'<span style="{style}">{html.escape(letter)}</span>')
        self.track.setText(f'<div style="font-size:22px">{"&nbsp;".join(parts)}</div>')

    def update_buttons(self, playing=False):
        self.stop_button.setEnabled(playing)
        self.replay_button.setEnabled(bool(self.text) and not playing)


# ---------------------------------------------------------------------------
# The conversation panel on the right
# ---------------------------------------------------------------------------

class Bubble(QFrame):
    clicked = Signal()

    def __init__(self, text, meta, kind):
        super().__init__()
        self.kind = kind
        self.setObjectName({"signed": "bubbleSigned", "typed": "bubbleTyped", "live": "bubbleLive"}[kind])
        self.setMaximumWidth(270)
        if kind == "typed":
            self.setCursor(Qt.PointingHandCursor)
            self.setToolTip("Click to sign this again")
        self.text = QLabel(text, objectName="bubbleText")
        self.text.setWordWrap(True)
        self.meta = QLabel(meta, objectName="bubbleMeta")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(2)
        layout.addWidget(self.text)
        layout.addWidget(self.meta)

    def mousePressEvent(self, event):
        if self.kind == "typed" and event.button() == Qt.LeftButton:
            self.clicked.emit()


class ChatPanel(QFrame):
    replay = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.setFixedWidth(370)

        title = QLabel("Conversation", objectName="panelTitle")
        clear = QPushButton("Clear chat", objectName="ghost")
        clear.clicked.connect(self.clear)
        header = QHBoxLayout()
        header.addWidget(title)
        header.addStretch()
        header.addWidget(clear)

        self.content = QWidget(objectName="chatContent")
        self.rows = QVBoxLayout(self.content)
        self.rows.setContentsMargins(0, 0, 6, 0)
        self.rows.setSpacing(10)
        self.rows.addStretch()
        self.empty = QLabel("Signed words appear here on the left.\nTyped messages appear on the right.",
                            objectName="muted")
        self.empty.setAlignment(Qt.AlignCenter)
        self.rows.addWidget(self.empty)
        self.live = Bubble("", "signing…", "live")
        self.live_row = self.row(self.live, left=True)
        self.live_row.hide()
        self.rows.addWidget(self.live_row)

        self.scroll = QScrollArea(objectName="chatScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.content)
        self.scroll.viewport().setAutoFillBackground(False)
        bar = self.scroll.verticalScrollBar()
        bar.rangeChanged.connect(lambda low, high: bar.setValue(high))

        self.footer = QStackedWidget()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        layout.addLayout(header)
        layout.addWidget(self.scroll, 1)
        layout.addWidget(self.footer)

    @staticmethod
    def row(bubble, left):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        if not left:
            layout.addStretch()
        layout.addWidget(bubble)
        if left:
            layout.addStretch()
        return row

    def add(self, bubble, left):
        self.empty.hide()
        self.rows.insertWidget(self.rows.count() - 1, self.row(bubble, left))
        return bubble

    def add_signed(self, word):
        stamp = datetime.now().strftime("%H:%M")
        self.add(Bubble(word, f"Signed  ·  {stamp}  ·  {len(word)} letters", "signed"), left=True)

    def add_typed(self, text):
        stamp = datetime.now().strftime("%H:%M")
        bubble = self.add(Bubble(text.upper(), f"You typed  ·  {stamp}  ·  click to replay", "typed"),
                          left=False)
        bubble.clicked.connect(lambda: self.replay.emit(text))

    def set_live(self, word):
        self.live.text.setText(word + "▍")
        self.live_row.setVisible(bool(word))
        if word:
            self.empty.hide()

    def clear(self):
        while self.rows.count() > 3:
            item = self.rows.takeAt(1)
            item.widget().deleteLater()
        self.live_row.hide()
        self.empty.show()


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SASL Translator")
        self.resize(1280, 780)
        self.mode = None

        # Top bar: title, mode switch, status.
        title = QLabel("SASL Translator", objectName="title")
        subtitle = QLabel("South African Sign Language fingerspelling", objectName="subtitle")
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addWidget(title)
        titles.addWidget(subtitle)

        segment = QFrame(objectName="segment")
        segment_layout = QHBoxLayout(segment)
        segment_layout.setContentsMargins(4, 4, 4, 4)
        segment_layout.setSpacing(4)
        self.read_button = QPushButton("✋  Read signs")
        self.type_button = QPushButton("⌨  Type to sign")
        group = QButtonGroup(self)
        for button in (self.read_button, self.type_button):
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            group.addButton(button)
            segment_layout.addWidget(button)
        self.read_button.clicked.connect(lambda: self.set_mode("read"))
        self.type_button.clicked.connect(lambda: self.set_mode("type"))

        self.status = QLabel(objectName="muted")
        self.set_status("Loading model…", MUTED)

        top = QHBoxLayout()
        top.addLayout(titles)
        top.addStretch()
        top.addWidget(segment)
        top.addStretch()
        top.addWidget(self.status)

        # Left: camera or sign stage.
        self.camera = CameraView()
        self.stats = QLabel("", objectName="muted")
        hints = QLabel("Space  end word     C  clear     Tab  type", objectName="muted")
        info = QHBoxLayout()
        info.addWidget(self.stats)
        info.addStretch()
        info.addWidget(hints)
        read_page = QFrame(objectName="panel")
        read_layout = QVBoxLayout(read_page)
        read_layout.setContentsMargins(18, 16, 18, 16)
        read_layout.setSpacing(12)
        read_layout.addWidget(self.camera, 1)
        read_layout.addLayout(info)

        self.signer = SignPage()
        self.pages = QStackedWidget()
        self.pages.addWidget(read_page)
        self.pages.addWidget(self.signer)

        # Right: conversation, with a footer that changes per mode.
        self.chat = ChatPanel()
        self.chat.replay.connect(self.sign)

        end_word = QPushButton("End word")
        end_word.clicked.connect(lambda: self.worker.send("end_word"))
        clear_word = QPushButton("Clear word")
        clear_word.clicked.connect(lambda: self.worker.send("clear"))
        read_footer = QWidget()
        read_footer_layout = QHBoxLayout(read_footer)
        read_footer_layout.setContentsMargins(0, 0, 0, 0)
        read_footer_layout.addWidget(end_word, 1)
        read_footer_layout.addWidget(clear_word, 1)

        self.input = QLineEdit()
        self.input.setPlaceholderText("Type a message to sign…")
        self.input.setValidator(QRegularExpressionValidator(QRegularExpression("[A-Za-z ]*"), self))
        self.input.returnPressed.connect(self.send)
        send = QPushButton("Sign  ➜", objectName="primary")
        send.clicked.connect(self.send)
        type_footer = QWidget()
        type_footer_layout = QHBoxLayout(type_footer)
        type_footer_layout.setContentsMargins(0, 0, 0, 0)
        type_footer_layout.addWidget(self.input, 1)
        type_footer_layout.addWidget(send)

        self.chat.footer.addWidget(read_footer)
        self.chat.footer.addWidget(type_footer)

        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(self.pages, 1)
        body.addWidget(self.chat)

        root = QWidget(objectName="root")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(22, 18, 22, 22)
        layout.setSpacing(16)
        layout.addLayout(top)
        layout.addLayout(body, 1)
        self.setCentralWidget(root)

        # Keyboard shortcuts, mirroring app.py.
        QShortcut(QKeySequence(Qt.Key_Tab), self, self.toggle_mode)
        QShortcut(QKeySequence("Ctrl+Q"), self, self.close)
        self.read_keys = [QShortcut(QKeySequence(Qt.Key_Space), self, lambda: self.worker.send("end_word")),
                          QShortcut(QKeySequence(Qt.Key_C), self, lambda: self.worker.send("clear"))]
        self.type_keys = [QShortcut(QKeySequence(Qt.Key_Escape), self, self.signer.stop)]

        # Camera thread.
        self.worker = CameraWorker()
        self.worker.ready.connect(lambda: self.set_status("Camera live", GOOD))
        self.worker.frame.connect(self.on_frame)
        self.worker.letter.connect(self.camera.flash_letter)
        self.worker.word.connect(self.chat.add_signed)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

        self.set_mode("read")

    def set_status(self, text, colour):
        self.status.setText(f'<span style="color:{colour}">●</span>&nbsp; {html.escape(text)}')

    def on_frame(self, image, status):
        self.camera.show_frame(image, status)
        self.chat.set_live(status["word"])
        if status["ready"]:
            self.stats.setText(f"Confidence {status['confidence']:.2f}     Cell spread {status['spread']:.1f}")
        else:
            self.stats.setText("Filling motion window…")

    def on_failed(self, message):
        self.camera.show_message(message + "\n\nYou can still use Type to sign.")
        self.set_status("Camera unavailable", BAD)

    def toggle_mode(self):
        self.set_mode("type" if self.mode == "read" else "read")

    def set_mode(self, mode):
        if mode == self.mode:
            return
        self.mode = mode
        reading = mode == "read"
        self.pages.setCurrentIndex(0 if reading else 1)
        self.chat.footer.setCurrentIndex(0 if reading else 1)
        self.read_button.setChecked(reading)
        self.type_button.setChecked(not reading)
        for shortcut in self.read_keys:
            shortcut.setEnabled(reading)
        for shortcut in self.type_keys:
            shortcut.setEnabled(not reading)

        # Same as app.py: the camera pauses while typing and starts fresh when you come back.
        self.worker.paused = not reading
        if reading:
            self.signer.stop()
            self.worker.send("reset")
            self.setFocus()
        else:
            self.chat.set_live("")
            self.input.setFocus()

    def send(self):
        text = " ".join(self.input.text().split())
        if not text:
            return
        self.input.clear()
        self.chat.add_typed(text)
        self.sign(text)

    def sign(self, text):
        self.set_mode("type")
        self.signer.play(text)

    def closeEvent(self, event):
        self.signer.stop()
        self.worker.running = False
        self.worker.wait(3000)
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    window = Window()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
