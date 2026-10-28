# dataset_dialog.py
# ---------------------------------------------------------------------------
# Центральный модальный диалог настроек съёмки датасета.
#
# Раньше все эти опции жили в нижнем углу карточки телеметрии: выпадающий
# список типов, четыре спинбокса и три чекбокса шириной в 240 пикселей. Там
# не было места ни на подписи, ни на объяснения, ни на превью, а любая новая
# настройка вытесняла старую.
#
# Здесь то же самое разложено по разделам с человеческими описаниями, а к
# глубине и сегментации добавлены их собственные настройки и живое превью.
# Диалог НИЧЕГО не рендерит сам: он только редактирует dict конфигурации
# (см. dataset_config) и возвращает его вызывающему.
# ---------------------------------------------------------------------------

from __future__ import annotations

import os

from PyQt6.QtCore import Qt, QRectF, QSize, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QDialog, QWidget, QFrame, QLabel, QPushButton, QCheckBox, QRadioButton,
    QButtonGroup, QSpinBox, QDoubleSpinBox, QLineEdit, QVBoxLayout,
    QHBoxLayout, QGridLayout, QScrollArea, QSizePolicy, QFileDialog,
    QColorDialog, QStackedWidget, QComboBox,
)

from src.rendering import lidar_presets
from src.ui import icons
from src.ui.hud import IconButton
from src.ui.ui_theme import (
    COLOR_ACCENT, COLOR_PURPLE, COLOR_SUCCESS, COLOR_TEAL, COLOR_TEXT,
    COLOR_TEXT_MUTED, COLOR_TEXT_DIM, COLOR_WARN, FONT_MONO, apply_hud_theme,
)
from src.ui import dataset_config as dscfg
from src.ui.depth_preview import depth_to_qimage, gradient_strip_qimage


# ---------------------------------------------------------------------------
# Мелкие фабрики виджетов. Оформление берётся из общей темы (ui_theme):
# здесь только размеры и поведение.
# ---------------------------------------------------------------------------
def _label(text, *, size=13, color=COLOR_TEXT, mono=False, bold=False,
           wrap=False):
    lbl = QLabel(text)
    lbl.setWordWrap(wrap)
    lbl.setStyleSheet(
        f"color: {color}; font-size: {size}px; background: transparent;"
        + (f" font-family: {FONT_MONO};" if mono else "")
        + (" font-weight: 600;" if bold else "")
    )
    return lbl


def _hint(text):
    """Пояснение под опцией — то, ради чего затевался этот диалог."""
    return _label(text, size=12, color=COLOR_TEXT_MUTED, wrap=True)


def _spin(rng, value, step, decimals=2, suffix="", width=100):
    sp = QDoubleSpinBox()
    # Без стрелок: в узком поле они съедали цифры. Колесо и ↑/↓ работают.
    sp.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
    sp.setRange(*rng)
    sp.setSingleStep(step)
    sp.setDecimals(decimals)
    sp.setValue(float(value))
    if suffix:
        sp.setSuffix(suffix)
    sp.setFixedHeight(28)
    sp.setFixedWidth(width)
    return sp


def _int_spin(rng, value, suffix="", width=100):
    sp = QSpinBox()
    # Без стрелок: в узком поле они съедали цифры. Колесо и ↑/↓ работают.
    sp.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
    sp.setRange(*rng)
    sp.setValue(int(value))
    if suffix:
        sp.setSuffix(suffix)
    sp.setFixedHeight(28)
    sp.setFixedWidth(width)
    return sp


def _check(text, checked=False, tip=""):
    box = QCheckBox(text)
    box.setChecked(bool(checked))
    box.setCursor(Qt.CursorShape.PointingHandCursor)
    if tip:
        box.setToolTip(tip)
    return box


def _radio(text, checked=False):
    btn = QRadioButton(text)
    btn.setChecked(bool(checked))
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    return btn


def _button(text, *, accent=False, width=None, icon=None):
    btn = QPushButton(text)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setFixedHeight(30)
    if width:
        btn.setFixedWidth(width)
    if accent:
        btn.setProperty("variant", "primary")
    if icon:
        color = "#FFFFFF" if accent else COLOR_TEXT
        btn.setIcon(icons.icon(icon, color, 14, active_color=color))
        btn.setIconSize(QSize(14, 14))
    return btn


def _hairline():
    line = QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet("background-color: rgba(255,255,255,20); border: none;")
    return line


class _Section(QFrame):
    """Блок настроек: заголовок, подпись и вертикальный стек — карточка в
    духе «Системных настроек» macOS."""

    def __init__(self, title, subtitle=""):
        super().__init__()
        self.setObjectName("DsSection")
        self.setStyleSheet(
            "QFrame#DsSection {"
            "  background: rgba(255,255,255,12);"
            "  border: none;"
            "  border-radius: 10px;"
            "}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 16)
        lay.setSpacing(6)

        lay.addWidget(_label(title, size=14, bold=True))
        if subtitle:
            lay.addWidget(_hint(subtitle))
        lay.addSpacing(6)

        self.body = QVBoxLayout()
        self.body.setSpacing(12)
        lay.addLayout(self.body)

    def add(self, widget_or_layout):
        if isinstance(widget_or_layout, QWidget):
            self.body.addWidget(widget_or_layout)
        else:
            self.body.addLayout(widget_or_layout)

    def add_option(self, control, hint_text):
        """Контрол + пояснение под ним, с отступом под индикатор."""
        wrap = QVBoxLayout()
        wrap.setSpacing(2)
        wrap.addWidget(control)
        hint = _hint(hint_text)
        hint.setContentsMargins(23, 0, 0, 0)
        wrap.addWidget(hint)
        self.body.addLayout(wrap)
        return control

    def add_field(self, title, hint_text, *widgets):
        """Строка «подпись — поля» с пояснением под ней."""
        wrap = QVBoxLayout()
        wrap.setSpacing(2)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(_label(title), 0, Qt.AlignmentFlag.AlignVCenter)
        row.addStretch(1)
        # Диапазон «от … до» рядом с подписью требует под 450 px минимума и
        # в одиночку решает, сколько колонок влезет в окно. Такие поля уходят
        # на свою строку под подписью.
        if len(widgets) >= 3:
            wrap.addLayout(row)
            row = QHBoxLayout()
            row.setSpacing(8)
            row.addStretch(1)
        for widget in widgets:
            row.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)
        wrap.addLayout(row)
        if hint_text:
            wrap.addWidget(_hint(hint_text))
        self.body.addLayout(wrap)


class _Columns(QWidget):
    """Раскладка разделов в N колонок, где N зависит от ширины окна.

    Раньше страница была жёстко трёхколоночной с минимумом 310 px на
    колонку: на развёрнутом во весь экран окне половина ширины пустовала,
    а всё содержимое всё равно приходилось прокручивать. Здесь число
    колонок пересчитывается на каждом изменении ширины, а разделы
    раскладываются жадно — очередной уходит в самую короткую колонку,
    поэтому низ страницы получается ровным и прокручивать почти нечего.
    """

    def __init__(self, min_col=340, max_col=560, max_cols=4, spacing=12):
        super().__init__()
        self._items: list[QWidget] = []
        self._cols = 0
        self._cw = 0
        self._min_col = int(min_col)
        self._min_cache = None
        self._max_col = int(max_col)
        self._max_cols = int(max_cols)
        self._spacing = int(spacing)
        self._row = QHBoxLayout(self)
        # Справа оставлен зазор под полосу прокрутки страницы.
        self._row.setContentsMargins(0, 2, 10, 2)
        self._row.setSpacing(spacing)

    def add(self, widget):
        self._items.append(widget)
        self._min_cache = None
        self._cols = 0            # заставить перестроить на ближайшем показе
        return widget

    def _eff_min(self):
        """Колонка не может быть уже самого широкого поля в разделах."""
        if self._min_cache is None:
            widest = max([w.minimumSizeHint().width() for w in self._items]
                         or [0])
            self._min_cache = max(self._min_col, widest)
        return self._min_cache

    def _usable(self, width):
        margins = self._row.contentsMargins()
        return max(1, int(width) - margins.left() - margins.right())

    def _wanted(self, width):
        if not self._items:
            return 1
        free = self._usable(width) + self._spacing
        fit = free // (self._eff_min() + self._spacing)
        return max(1, min(self._max_cols, len(self._items), int(fit)))

    @staticmethod
    def _item_height(widget, width):
        # У разделов внутри есть переносимые подписи, поэтому высота зависит
        # от ширины колонки — sizeHint по текущей ширине тут врёт.
        if widget.hasHeightForWidth():
            return max(1, widget.heightForWidth(width))
        return max(1, widget.sizeHint().height())

    def col_width(self, width):
        cols = self._wanted(width)
        free = self._usable(width) - (cols - 1) * self._spacing
        return max(self._eff_min(), min(self._max_col, free // cols))

    def ideal_height(self, width):
        """Высота, при которой странице не понадобится прокрутка."""
        cols = self._wanted(width)
        cw = self.col_width(width)
        heights = [0] * cols
        for widget in self._items:
            idx = heights.index(min(heights))
            heights[idx] += self._item_height(widget, cw) + self._spacing
        top, _, bottom = (self._row.contentsMargins().top(), 0,
                          self._row.contentsMargins().bottom())
        return max(heights or [0]) + top + bottom

    def _relayout(self, cols):
        # Сначала вынимаем разделы из старых колонок, иначе deleteLater
        # унесёт их с собой.
        for widget in self._items:
            widget.setParent(None)
        while self._row.count():
            item = self._row.takeAt(0)
            holder = item.widget()
            if holder is not None:
                holder.deleteLater()

        cw = self.col_width(self.width())
        lays, heights = [], []
        for _ in range(cols):
            holder = QWidget()
            lay = QVBoxLayout(holder)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(self._spacing)
            # Без потолка одинокий раздел растягивался бы на всю ширину
            # экрана, и строка подписи уезжала от своего поля на метр.
            holder.setFixedWidth(cw)
            lays.append(lay)
            heights.append(0)
            self._row.addWidget(holder, 1)
        self._row.addStretch(1)

        for widget in self._items:
            idx = heights.index(min(heights))
            lays[idx].addWidget(widget)
            widget.setVisible(True)   # setParent(None) выставил скрытие явно
            heights[idx] += self._item_height(widget, cw)
        # Колонку с растягивающимся разделом (превью глубины) распорка снизу
        # прижала бы к верху и оставила бы превью крошечным.
        for lay in lays:
            grows = any(
                lay.itemAt(i).widget() is not None
                and lay.itemAt(i).widget().sizePolicy().verticalPolicy()
                == QSizePolicy.Policy.Expanding
                for i in range(lay.count())
            )
            if not grows:
                lay.addStretch(1)
        self._cols = cols
        self._cw = cw

    def resizeEvent(self, event):
        super().resizeEvent(event)
        cols = self._wanted(self.width())
        if cols != self._cols or self.col_width(self.width()) != self._cw:
            self._relayout(cols)


class _NavButton(QPushButton):
    """Пункт бокового списка страниц: цветная плитка-иконка, заголовок и
    подпись-состояние (как в «Системных настройках» macOS)."""

    def __init__(self, title, subtitle, icon_name="dot", tint=COLOR_ACCENT):
        super().__init__()
        self._title = title
        self._subtitle = subtitle
        self._icon = icon_name
        self._tint = tint
        self._hover = False
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet("QPushButton { min-height: 48px; max-height: 48px; }")
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Fixed)
        self.setToolTip(subtitle)

    def set_subtitle(self, text):
        if text != self._subtitle:
            self._subtitle = text
            self.setToolTip(text)
            self.update()

    # Высота из QSS (min-height у QPushButton) перебивает setFixedHeight,
    # поэтому размер задаётся подсказками.
    def sizeHint(self):
        return QSize(200, 48)

    def minimumSizeHint(self):
        return QSize(120, 48)

    def enterEvent(self, e):
        self._hover = True
        self.update()
        super().enterEvent(e)

    def leaveEvent(self, e):
        self._hover = False
        self.update()
        super().leaveEvent(e)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect())
        on = self.isChecked()
        if on or self._hover:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(COLOR_ACCENT) if on else QColor(255, 255, 255, 18))
            p.drawRoundedRect(r, 8, 8)
        tile = QRectF(8, (r.height() - 28) / 2, 28, 28)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(self._tint))
        p.drawRoundedRect(tile, 7, 7)
        pm = icons.pixmap(self._icon, "#FFFFFF", 16)
        p.drawPixmap(QRectF(tile.x() + 6, tile.y() + 6, 16, 16), pm,
                     QRectF(pm.rect()))
        f = QFont(self.font())
        f.setPixelSize(13)
        f.setWeight(QFont.Weight.DemiBold if on else QFont.Weight.Medium)
        p.setFont(f)
        p.setPen(QColor("#FFFFFF" if on else COLOR_TEXT))
        x = tile.right() + 10
        w = r.width() - x - 8
        p.drawText(QRectF(x, 6, w, 18), int(Qt.AlignmentFlag.AlignVCenter),
                   self._title)
        f.setPixelSize(11)
        f.setWeight(QFont.Weight.Normal)
        p.setFont(f)
        p.setPen(QColor(255, 255, 255, 200) if on else QColor(COLOR_TEXT_MUTED))
        p.drawText(QRectF(x, 24, w, 16), int(Qt.AlignmentFlag.AlignVCenter),
                   QFontMetrics(f).elidedText(self._subtitle,
                                              Qt.TextElideMode.ElideRight,
                                              int(w)))
        p.end()


class _Swatch(QPushButton):
    """Квадратик цвета класса сегментации; клик открывает палитру."""

    colorPicked = pyqtSignal(tuple)

    def __init__(self, rgb):
        super().__init__()
        self._rgb = tuple(rgb)
        self.setFixedSize(QSize(30, 24))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(self._pick)
        self._refresh()

    def rgb(self):
        return self._rgb

    def set_rgb(self, rgb):
        self._rgb = tuple(int(c) for c in rgb)
        self._refresh()

    def _refresh(self):
        r, g, b = self._rgb
        self.setToolTip(f"RGB {r}, {g}, {b} — нажмите, чтобы изменить")
        self.setStyleSheet(
            "QPushButton {"
            f"  background-color: rgb({r},{g},{b});"
            "  border: 1px solid rgba(255,255,255,40);"
            "  border-radius: 6px;"
            "}"
            f"QPushButton:hover {{ border: 2px solid {COLOR_ACCENT}; }}"
        )

    def _pick(self):
        r, g, b = self._rgb
        color = QColorDialog.getColor(
            QColor(r, g, b), self, "Цвет класса сегментации")
        if color.isValid():
            self.set_rgb((color.red(), color.green(), color.blue()))
            self.colorPicked.emit(self._rgb)


# ---------------------------------------------------------------------------
# Диалог
# ---------------------------------------------------------------------------
class DatasetSettingsDialog(QDialog):
    """Настройки съёмки датасета.

    После `exec()` смотрите `action`:
        "start"  — пользователь нажал «Начать съёмку»;
        "save"   — сохранил настройки и закрыл;
        None     — отменил (конфиг менять не нужно).
    Актуальный конфиг всегда в `config` (нормализованный).
    """

    # Потолок нужен только чтобы на 4K диалог не растянулся на два
    # метра текста; во всём остальном он занимает почти всё окно.
    CARD_MAX = (2200, 1500)
    CARD_MARGIN = (72, 56)

    def __init__(self, config, parent=None, panda_app=None):
        super().__init__(parent)
        self.config = dscfg.normalize(config)
        self.action = None
        self._panda_app = panda_app
        self._swatches: dict = {}
        # Сигналы контролов прилетают уже во время сборки (QButtonGroup
        # переключает радиокнопки), а обработчики трогают виджеты из ещё не
        # построенных разделов. Пока флаг не поднят — они ничего не делают.
        self._ready = False

        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setModal(True)
        # Прозрачный корень: карточка и разделы задают фон сами, а вложенные
        # контейнеры не должны закрашивать их сплошным цветом.
        apply_hud_theme(self)

        self._backdrop = QFrame(self)
        self._backdrop.setStyleSheet("background-color: rgba(0, 0, 0, 170);")
        self._backdrop.lower()

        self.card = QFrame(self)
        self.card.setObjectName("DsCard")
        self.card.setStyleSheet(
            "QFrame#DsCard {"
            "  background-color: rgb(30, 30, 32);"
            "  border: 1px solid rgba(255,255,255,24);"
            "  border-radius: 14px;"
            "}"
        )

        card_lay = QVBoxLayout(self.card)
        card_lay.setContentsMargins(20, 18, 20, 16)
        card_lay.setSpacing(14)
        card_lay.addLayout(self._build_header())
        card_lay.addLayout(self._build_body(), 1)
        card_lay.addWidget(_hairline())
        card_lay.addLayout(self._build_footer())

        outer = QGridLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._backdrop, 0, 0)
        outer.addWidget(self.card, 0, 0, Qt.AlignmentFlag.AlignCenter)

        self._ready = True
        self._sync_enabled()

        # Живое превью глубины: тянем кадры из того же буфера, что кормит
        # оверлей в углу экрана, но раскрашиваем ПАРАМЕТРАМИ ДАТАСЕТА.
        self._preview_timer = QTimer(self)
        self._preview_timer.timeout.connect(self._tick_preview)
        self._preview_timer.start(200)
        self._tick_preview()

    # ------------------------------------------------------------------
    # Шапка и подвал
    # ------------------------------------------------------------------
    def _build_header(self):
        row = QHBoxLayout()
        row.setSpacing(12)
        tile = QLabel()
        tile.setFixedSize(34, 34)
        tile.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tile.setPixmap(icons.pixmap("stack", "#FFFFFF", 20))
        tile.setStyleSheet(
            "QLabel { border-radius: 9px; background: qlineargradient("
            "x1:0, y1:0, x2:1, y2:1, stop:0 #409CFF, stop:1 #5E5CE6); }")
        row.addWidget(tile, 0, Qt.AlignmentFlag.AlignVCenter)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addWidget(_label("Съёмка датасета", size=17, bold=True))
        self.lbl_summary = _label("", size=12, color=COLOR_TEXT_MUTED)
        titles.addWidget(self.lbl_summary)
        row.addLayout(titles)
        row.addStretch(1)

        btn_close = IconButton("close", "Закрыть без сохранения · Esc",
                               size=30, icon_size=16, filled=True)
        btn_close.clicked.connect(self.reject)
        row.addWidget(btn_close, 0, Qt.AlignmentFlag.AlignTop)
        return row

    def _build_footer(self):
        row = QHBoxLayout()
        row.setSpacing(8)

        btn_reset = _button("Сбросить", icon="rotate_ccw")
        btn_reset.setProperty("variant", "ghost")
        btn_reset.setToolTip("Вернуть все настройки к значениям по умолчанию")
        btn_reset.clicked.connect(self._on_reset)
        row.addWidget(btn_reset, 0)

        self.lbl_footer_hint = _label("", size=12, color=COLOR_TEXT_MUTED,
                                      wrap=True)
        row.addWidget(self.lbl_footer_hint, 1)

        btn_cancel = _button("Отмена")
        btn_cancel.clicked.connect(self.reject)
        row.addWidget(btn_cancel, 0)

        btn_save = _button("Сохранить")
        btn_save.setToolTip("Запомнить настройки и закрыть, ничего не снимая")
        btn_save.clicked.connect(lambda: self._finish("save"))
        row.addWidget(btn_save, 0)

        self.btn_start = _button("Начать съёмку", accent=True, icon="record")
        self.btn_start.clicked.connect(lambda: self._finish("start"))
        row.addWidget(self.btn_start, 0)
        return row

    # ------------------------------------------------------------------
    # Содержимое
    # ------------------------------------------------------------------
    def _build_body(self):
        """Боковой список страниц + стек самих страниц.

        Всё содержимое раньше жило в одной прокрутке из трёх колонок: даже
        на весь экран приходилось листать, а лидар с его двумя десятками
        полей выталкивал остальное далеко вниз. Теперь разделы разложены по
        страницам, каждая страница сама раскладывается в столько колонок,
        сколько влезает по ширине, и почти всегда помещается целиком.
        """
        row = QHBoxLayout()
        row.setSpacing(14)

        self.stack = QStackedWidget()

        self._nav_buttons = {}
        self.grp_nav = QButtonGroup(self)
        self.grp_nav.setExclusive(True)

        nav_holder = QWidget()
        nav_holder.setFixedWidth(220)
        nav = QVBoxLayout(nav_holder)
        nav.setContentsMargins(0, 0, 0, 0)
        nav.setSpacing(2)

        page_icons = {
            "scope": ("stack", COLOR_ACCENT),
            "capture": ("camera", COLOR_WARN),
            "depth": ("depth", COLOR_TEAL),
            "segmentation": ("mask", COLOR_PURPLE),
            "lidar": ("lidar", COLOR_SUCCESS),
        }
        pages = [
            ("scope", "Съёмка", "объём, выходы, наполнение",
             [self._section_scope(), self._section_outputs(),
              self._section_volume()]),
            ("capture", "Камера и сцена", "поза, свет, усложнения",
             [self._section_camera(), self._section_lighting(),
              self._section_scene()]),
            ("depth", "Глубина", "превью и диапазон",
             [self._section_depth_preview(), self._section_depth_range()]),
            ("segmentation", "Сегментация", "палитра классов",
             [self._section_segmentation()]),
            ("lidar", "Лидар", "сенсор, развёртка, вывод",
             [self._section_lidar_model(), self._section_lidar_sensor(),
              self._section_lidar_pattern(), self._section_lidar_output()]),
        ]

        for index, (key, title, subtitle, sections) in enumerate(pages):
            btn = _NavButton(title, subtitle, *page_icons[key])
            btn.clicked.connect(
                lambda _=False, i=index: self._go_page(i))
            if key == "depth":
                self._depth_page = index
            self.grp_nav.addButton(btn, index)
            self._nav_buttons[key] = btn
            nav.addWidget(btn)
            self.stack.addWidget(self._build_page(sections))

        nav.addStretch(1)
        self._nav_subtitles = {k: b._subtitle
                               for k, b in self._nav_buttons.items()}

        # Подпись «отличается от паспорта» должна следить за каждым полем
        # лидара. Подключаем здесь, когда построены все четыре его раздела.
        for spin in self._lidar_widgets().values():
            spin.valueChanged.connect(self._refresh_lidar_passport)
        self.grp_nav.button(0).setChecked(True)

        row.addWidget(nav_holder, 0)
        row.addWidget(self.stack, 1)
        return row

    def _go_page(self, index):
        index = max(0, min(self.stack.count() - 1, int(index)))
        self.stack.setCurrentIndex(index)
        btn = self.grp_nav.button(index)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)
        # Превью глубины считается только на своей странице, поэтому при
        # переходе его надо разбудить сразу, не дожидаясь тика таймера.
        if index == getattr(self, "_depth_page", -1):
            QTimer.singleShot(0, self._tick_preview)

    def _build_page(self, sections):
        """Одна страница: прокрутка на случай низкого окна + авто-колонки."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        columns = _Columns()
        for section in sections:
            columns.add(section)
        scroll.setWidget(columns)
        return scroll

    # -- Объём съёмки ---------------------------------------------------
    def _section_scope(self):
        sec = _Section(
            "Объём съёмки",
            "Сколько раз пересобрать сцену и куда сложить результат.",
        )
        self.spn_count = _int_spin((1, 100000), self.config["count"])
        self.spn_count.valueChanged.connect(self._update_summary)
        sec.add_field(
            "Наполнений",
            "Каждое наполнение — заново сгенерированный груз. С одного "
            "наполнения снимается столько кадров, сколько даёт раздел "
            "«Камера».",
            self.spn_count,
        )

        # wrap=True: строка длинная, а без переноса она задаёт минимальную
        # ширину всей колонки и ломает раскладку на узком окне.
        self.lbl_frames = _label("", size=12, color=COLOR_ACCENT, mono=True,
                                 wrap=True)
        sec.add(self.lbl_frames)

        path_row = QHBoxLayout()
        path_row.setSpacing(6)
        self.edt_out = QLineEdit(self.config["output_dir"])
        self.edt_out.setFixedHeight(30)
        btn_browse = _button("Обзор…", icon="folder")
        btn_browse.clicked.connect(self._on_browse)
        path_row.addWidget(self.edt_out, 1)
        path_row.addWidget(btn_browse, 0)

        wrap = QVBoxLayout()
        wrap.setSpacing(2)
        wrap.addWidget(_label("Каталог вывода"))
        wrap.addLayout(path_row)
        wrap.addWidget(_hint(
            "Все файлы кадра (цвет, глубина, маска, json) складываются сюда "
            "рядом друг с другом и различаются суффиксом имени. Относительный "
            "путь считается от корня проекта."
        ))
        sec.add(wrap)
        return sec

    # -- Что сохранять --------------------------------------------------
    def _section_outputs(self):
        sec = _Section(
            "Что сохранять",
            "Раньше это решал «тип датасета». Теперь выходы независимы: "
            "можно снять маску без цветного кадра или глубину вместе с "
            "маской за один проход.",
        )
        outputs = self.config["outputs"]
        self.chk_out = {}

        specs = [
            ("color", "Цветной кадр",
             "Обычный рендер сцены с дисторсией и кропом — файл без "
             "суффикса."),
            ("depth", "Карта глубины",
             "Файл с суффиксом _depth. Настройки диапазона и палитры — "
             "в разделе «Глубина»."),
            ("segmentation", "Маска сегментации",
             "Файл с суффиксом _seg: плоские цвета классов без "
             "постобработки. Цвета — в разделе «Сегментация»."),
            ("lidar", "Облако точек (ply)",
             "Файл с суффиксом _lidar: съёмка виртуальным 3D-лидаром с той "
             "же позы, что и кадр. Развёртка и шум — в разделе «Лидар»."),
            ("json", "Метаданные (json)",
             "Поза камеры, объём, интринсики, параметры дисторсии, палитра "
             "классов и все опции этого кадра."),
        ]
        for key, title, hint in specs:
            box = _check(title, outputs.get(key, False))
            box.toggled.connect(self._on_outputs_changed)
            self.chk_out[key] = box
            sec.add_option(box, hint)

        self.lbl_out_warn = _label("", size=12, color=COLOR_WARN, wrap=True)
        sec.add(self.lbl_out_warn)
        return sec

    # -- Наполнение -----------------------------------------------------
    def _section_volume(self):
        sec = _Section(
            "Наполнение кузова",
            "Как выбирается объём груза от кадра к кадру.",
        )
        vol = self.config["volume"]
        self.grp_volume = QButtonGroup(self)
        self.rb_vol_ramp = _radio("Линейный рост",
                                  vol["mode"] == "ramp")
        self.rb_vol_random = _radio("Случайный объём",
                                    vol["mode"] == "random")
        for btn in (self.rb_vol_ramp, self.rb_vol_random):
            self.grp_volume.addButton(btn)
            btn.toggled.connect(self._sync_enabled)

        sec.add_option(self.rb_vol_ramp,
                       "Объём равномерно растёт от нуля до паспортного "
                       "максимума за все наполнения — предсказуемое покрытие "
                       "диапазона.")
        sec.add_option(self.rb_vol_random,
                       "Каждое наполнение — случайный объём от нуля до "
                       "потолка. Доли ниже позволяют подмешать крайние "
                       "случаи.")

        self.spn_full = _int_spin((0, 100), vol["full_pct"], suffix="%")
        self.spn_empty = _int_spin((0, 100), vol["empty_pct"], suffix="%")
        self.spn_full.valueChanged.connect(
            lambda v: self._clamp_pair(self.spn_full, self.spn_empty, v))
        self.spn_empty.valueChanged.connect(
            lambda v: self._clamp_pair(self.spn_empty, self.spn_full, v))
        sec.add_field(
            "Полный кузов",
            "Доля кадров с объёмом 95–100% потолка.",
            self.spn_full,
        )
        sec.add_field(
            "Пустой кузов",
            "Доля кадров совсем без груза — датасету нужны и такие примеры. "
            "Сумма долей не превышает 100%, остальное — равномерно "
            "случайный объём.",
            self.spn_empty,
        )
        self.spn_ceiling = _spin((0.1, 3.0), vol["ceiling_k"], 0.05,
                                 decimals=2, width=78)
        sec.add_field(
            "Потолок",
            "Множитель к паспортному max_volume. 1.35 означает, что "
            "допускается перегруз до 135% — это валидный кейс на практике.",
            self.spn_ceiling,
        )
        return sec

    # -- Камера ---------------------------------------------------------
    def _section_camera(self):
        sec = _Section(
            "Камера",
            "Что делать с позой камеры на каждом наполнении. Базовая поза — "
            "та, что выставлена в окне сейчас.",
        )
        cam = self.config["camera"]
        self.grp_camera = QButtonGroup(self)
        self.rb_cam_fixed = _radio("Только базовая поза",
                                   cam["mode"] == "fixed")
        self.rb_cam_variants = _radio("Набор отклонений",
                                      cam["mode"] == "variants")
        self.rb_cam_random = _radio("Случайная поза",
                                    cam["mode"] == "random")
        for btn in (self.rb_cam_fixed, self.rb_cam_variants,
                    self.rb_cam_random):
            self.grp_camera.addButton(btn)
            btn.toggled.connect(self._sync_enabled)

        sec.add_option(self.rb_cam_fixed,
                       "Один кадр с наполнения, камера не двигается.")
        sec.add_option(self.rb_cam_variants,
                       "Детерминированная сетка отклонений — по кадру на "
                       "каждое включённое ниже.")
        sec.add_option(self.rb_cam_random,
                       "Случайное отклонение в тех же рамках, заданное число "
                       "кадров с наполнения.")

        self.chk_var = {}
        specs = [
            ("originals", "Базовая поза",
             "По кадру на каждый включённый тип освещения."),
            ("angles", "Повороты ±",
             "Четыре кадра: ±угол по рысканью и ±угол по тангажу."),
            ("offsets", "Сдвиги ±",
             "Четыре кадра: ±смещение по горизонтали и по вертикали."),
            ("random_combined", "Случайная комбинация",
             "Один кадр со случайными поворотом и сдвигом сразу."),
        ]
        for key, title, hint in specs:
            box = _check(title, cam["variants"].get(key, True))
            box.toggled.connect(self._update_summary)
            self.chk_var[key] = box
            sec.add_option(box, hint)

        self.spn_samples = _int_spin((1, 64), cam["samples"])
        self.spn_samples.valueChanged.connect(self._update_summary)
        sec.add_field("Случайных кадров",
                      "Сколько случайных поз снять с одного наполнения.",
                      self.spn_samples)

        self.spn_angle = _spin((0.0, 90.0), cam["angle_deg"], 1.0,
                               decimals=1, suffix="°", width=78)
        self.spn_offset = _spin((0.0, 5.0), cam["offset_m"], 0.01,
                                decimals=3, suffix=" м", width=88)
        sec.add_field("Предел поворота",
                      "Максимальное отклонение по рысканью и тангажу.",
                      self.spn_angle)
        sec.add_field("Предел сдвига",
                      "Максимальное смещение камеры вбок и по высоте.",
                      self.spn_offset)
        return sec

    # -- Освещение ------------------------------------------------------
    def _section_lighting(self):
        sec = _Section(
            "Освещение",
            "Свет ставится перед каждым кадром и возвращается к исходному "
            "после съёмки.",
        )
        light = self.config["lighting"]
        self.grp_light = QButtonGroup(self)
        self.rb_light_cycle = _radio("Чередование типов",
                                     light["mode"] == "cycle")
        self.rb_light_overhead = _radio("Солнце в зените",
                                        light["mode"] == "overhead")
        self.rb_light_current = _radio("Как в окне",
                                       light["mode"] == "current")
        for btn in (self.rb_light_cycle, self.rb_light_overhead,
                    self.rb_light_current):
            self.grp_light.addButton(btn)
            btn.toggled.connect(self._sync_enabled)

        sec.add_option(self.rb_light_cycle,
                       "Кадры по очереди получают один из включённых ниже "
                       "типов света.")
        sec.add_option(self.rb_light_overhead,
                       "Солнце жёстко направлено сверху вниз: минимум теней, "
                       "ровная освещённость груза.")
        sec.add_option(self.rb_light_current,
                       "Время суток берётся из ползунка в окне и не меняется.")

        self.chk_light = {}
        specs = [
            ("day", "День",
             "Случайное время в интервале 10:00–16:00."),
            ("dusk", "Сумерки",
             "Случайное утро 05:00–06:15 либо вечер 19:30–21:15 — низкое "
             "солнце и длинные тени."),
            ("shadow", "Тень пополам",
             "Дневной свет плюс теневая полоса, рассекающая кузов: тень "
             "накладывается только на цветной кадр, разметка не страдает."),
        ]
        for key, title, hint in specs:
            box = _check(title, light["cycle"].get(key, True))
            box.toggled.connect(self._update_summary)
            self.chk_light[key] = box
            sec.add_option(box, hint)
        return sec

    # -- Сцена ----------------------------------------------------------
    def _section_scene(self):
        sec = _Section(
            "Сцена",
            "Необязательные усложнения кадра.",
        )
        scene = self.config["scene"]
        self.chk_cloth = _check("Ткань на борту", scene["cloth"])
        sec.add_option(self.chk_cloth,
                       "Тент, свисающий с борта: физическая симуляция "
                       "провиса, складок и полоскания на ветру. Место "
                       "крепления, размер и сила ветра случайны от кадра к "
                       "кадру. В маске сегментации — отдельный класс.")
        self.spn_cloth_p = _spin((0.0, 1.0), scene["cloth_probability"], 0.05,
                                 decimals=2, width=78)
        self.chk_cloth.toggled.connect(self._sync_enabled)
        sec.add_field("Доля кадров с тканью",
                      "1.00 — ткань всегда; меньше единицы оставляет часть "
                      "кадров без неё, чтобы в датасете были и негативные "
                      "примеры.",
                      self.spn_cloth_p)

        self.chk_bg = _check("Случайный фон", scene["random_background"])
        sec.add_option(self.chk_bg,
                       "Фон сцены на цветном кадре заменяется случайной "
                       "картинкой из assets/backgrounds; кузов и груз "
                       "остаются. Глубина и маска не меняются — они и "
                       "задают вырез переднего плана.")
        return sec

    # -- Глубина --------------------------------------------------------
    def _section_depth_preview(self):
        sec = _Section(
            "Глубина · превью",
            "Живой кадр из того же буфера, что кормит оверлей в углу окна, "
            "но раскрашенный ПАРАМЕТРАМИ ДАТАСЕТА. Сам оверлей эти "
            "настройки не трогают.",
        )
        # Превью тянется по высоте: на широком окне карточка выше самой
        # длинной страницы, и пустое место логично отдать картинке.
        sec.setSizePolicy(QSizePolicy.Policy.Preferred,
                          QSizePolicy.Policy.Expanding)
        depth = self.config["depth"]

        self.depth_canvas = QLabel()
        self.depth_canvas.setMinimumHeight(200)
        self.depth_canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.depth_canvas.setSizePolicy(QSizePolicy.Policy.Expanding,
                                        QSizePolicy.Policy.Expanding)
        self.depth_canvas.setStyleSheet(
            "background-color: #000000; border-radius: 8px;"
            f"color: {COLOR_TEXT_MUTED}; font-size: 12px;"
        )
        self.depth_canvas.setText("Превью недоступно")
        sec.add(self.depth_canvas)

        self.depth_legend = QLabel()
        self.depth_legend.setFixedHeight(10)
        self.depth_legend.setStyleSheet("border-radius: 3px;")
        sec.add(self.depth_legend)

        legend_row = QHBoxLayout()
        legend_row.addWidget(_label("дальше", size=11,
                                    color=COLOR_TEXT_MUTED), 0)
        legend_row.addStretch(1)
        legend_row.addWidget(_label("ближе", size=11,
                                    color=COLOR_TEXT_MUTED), 0)
        sec.add(legend_row)

        self.grp_depth_color = QButtonGroup(self)
        self.rb_depth_gray = _radio("Чёрно-белая", depth["grayscale"])
        self.rb_depth_rainbow = _radio("Цветная", not depth["grayscale"])
        for btn in (self.rb_depth_gray, self.rb_depth_rainbow):
            self.grp_depth_color.addButton(btn)
            btn.toggled.connect(self._tick_preview)
        sec.add_option(self.rb_depth_gray,
                       "Яркость линейно кодирует расстояние — то, что обычно "
                       "и нужно модели.")
        sec.add_option(self.rb_depth_rainbow,
                       "Радужный градиент: читается глазом, но как обучающий "
                       "сигнал хуже.")
        return sec

    def _section_depth_range(self):
        sec = _Section(
            "Глубина · диапазон",
            "Что именно попадает в шкалу сохраняемой карты.",
        )
        depth = self.config["depth"]

        # Границы шкалы заданы ДОЛЕЙ дальней плоскости, а не метрами: шейдер
        # линеаризует z как (2*near) / (far + near - z*(far - near)), то есть
        # получает расстояние, поделённое на far. Метровый эквивалент
        # показываем строкой ниже, чтобы значения читались.
        self.spn_grad_a = _spin((0.0, 1.0), depth["grad_start"], 0.01,
                                decimals=3, width=78)
        self.spn_grad_b = _spin((0.0, 1.0), depth["grad_end"], 0.01,
                                decimals=3, width=78)
        for spin in (self.spn_grad_a, self.spn_grad_b):
            spin.valueChanged.connect(self._tick_preview)
        sec.add_field("Начало шкалы",
                      "Ближний край диапазона, доля дальней плоскости. Всё, "
                      "что ближе, сливается в один цвет.",
                      self.spn_grad_a)
        sec.add_field("Конец шкалы",
                      "Дальний край диапазона. Чем уже диапазон, тем больше "
                      "разрешение по глубине внутри кузова.",
                      self.spn_grad_b)
        self.lbl_grad_meters = _label("", size=12, color=COLOR_ACCENT,
                                      mono=True, wrap=True)
        sec.add(self.lbl_grad_meters)

        self.spn_near = _spin((0.001, 1000.0), depth["near"], 0.01,
                              decimals=3, suffix=" м")
        self.spn_far = _spin((0.01, 10000.0), depth["far"], 1.0,
                             decimals=1, suffix=" м")
        for spin in (self.spn_near, self.spn_far):
            spin.valueChanged.connect(self._tick_preview)
        sec.add_field("Ближняя плоскость",
                      "Ближняя плоскость отсечения камеры глубины.",
                      self.spn_near)
        sec.add_field("Дальняя плоскость",
                      "Дальняя плоскость отсечения. Она же задаёт точность "
                      "z-буфера: слишком большое значение съедает "
                      "разрешение вблизи.",
                      self.spn_far)

        btn_take = _button("Взять из окна")
        btn_take.setToolTip(
            "Скопировать значения из настроек живого оверлея глубины")
        btn_take.clicked.connect(self._on_take_depth_from_live)
        sec.add(btn_take)
        return sec

    # -- Сегментация ----------------------------------------------------
    def _section_segmentation(self):
        sec = _Section(
            "Сегментация",
            "Цвета классов в маске. Они же уходят в json как легенда и "
            "используются для выреза переднего плана при замене фона.",
        )
        try:
            from src.rendering.segmentation_renderer import (
                SEG_COLORS, SEG_BACKGROUND, SEG_LABELS,
            )
        except Exception as exc:
            sec.add(_hint(f"Палитра недоступна: {exc}"))
            return sec

        palette = dict(self.config["segmentation"].get("palette") or {})
        base = {"background": tuple(SEG_BACKGROUND)}
        base.update({k: tuple(v) for k, v in SEG_COLORS.items()})

        labels = dict(SEG_LABELS)
        labels["background"] = ("Фон", "Всё, что не относится к классам выше")

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        order = [k for k in ("cargo", "cuzov", "cloth", "other", "ground")
                 if k in base] + ["background"]
        for row, key in enumerate(order):
            rgb = tuple(palette.get(key, base[key]))
            swatch = _Swatch(rgb)
            self._swatches[key] = swatch
            title, hint = labels.get(key, (key, ""))
            grid.addWidget(swatch, row, 0, Qt.AlignmentFlag.AlignTop)
            text = QVBoxLayout()
            text.setSpacing(1)
            text.addWidget(_label(title))
            text.addWidget(_hint(hint))
            holder = QWidget()
            holder.setLayout(text)
            grid.addWidget(holder, row, 1)
        grid.setColumnStretch(1, 1)
        sec.add(grid)

        sec.add(_hint(
            "Классы «Груз», «Кузов» и «Ткань» разбираются по цвету при "
            "замене фона, поэтому держите их различимыми — цвета, "
            "отличающиеся меньше чем на 40 по каналу, могут слиться."
        ))

        btn_reset = _button("Вернуть стандартные цвета")
        btn_reset.clicked.connect(self._on_reset_palette)
        sec.add(btn_reset)
        return sec

    # -- Лидар ----------------------------------------------------------
    def _section_lidar_model(self):
        sec = _Section(
            "Лидар · модель сенсора",
            "Паспорта реальных лидаров: развёртка, частоты, дальность, шум и "
            "длительность кадра — по документации производителей. Выбор "
            "пресета переписывает поля ниже; систему координат файла, цвет и "
            "формат ply он не трогает. Поля можно и дальше крутить — пресет "
            "остаётся, а ниже видно, чем настройки отличаются от паспорта.",
        )
        lid = self.config["lidar"]

        self.cmb_lid_preset = QComboBox()
        self.cmb_lid_preset.setFixedHeight(30)
        self.cmb_lid_preset.setCursor(Qt.CursorShape.PointingHandCursor)
        for name in lidar_presets.preset_names():
            self.cmb_lid_preset.addItem(lidar_presets.preset_title(name), name)
        index = self.cmb_lid_preset.findData(
            lid.get("preset", lidar_presets.CUSTOM))
        self.cmb_lid_preset.setCurrentIndex(max(0, index))
        self.cmb_lid_preset.currentIndexChanged.connect(self._on_lidar_preset)
        sec.add(self.cmb_lid_preset)

        self.lbl_lid_passport = _hint("")
        sec.add(self.lbl_lid_passport)
        self.lbl_lid_diff = _label("", size=12, color=COLOR_WARN, wrap=True)
        sec.add(self.lbl_lid_diff)

        self.btn_lid_reapply = _button("Вернуть паспортные значения",
                                       icon="rotate_ccw")
        self.btn_lid_reapply.clicked.connect(
            lambda: self._apply_lidar_preset(self._lidar_preset()))
        sec.add(self.btn_lid_reapply)

        self.spn_lid_mount = _spin((-180.0, 180.0), lid["mount_pitch_deg"],
                                   5.0, decimals=1, suffix="°", width=88)
        sec.add_field(
            "Установка",
            "Угол места, под которым сенсор видит ось камеры: сенсор "
            "наклонён вперёд вокруг оси «вправо» камеры и дальше ходит "
            "вместе с ней. 0° — ось вращения смотрит вверх камеры, 90° — "
            "купол вдоль взгляда, как у лидара, подвешенного куполом к "
            "кузову: зенит в центре кадра, на кузов ложится больше всего "
            "точек, зато кольца у зенита реже (у JT128 1.1–1.7°). 45° — "
            "кадр в середине купола: точек меньше, ряды ровнее. 180° — "
            "вверх ногами. Robin смотрит вперёд, но его обзор смещён вниз "
            "(+15…−55°), поэтому у пресета −20°.",
            self.spn_lid_mount,
        )
        return sec

    def _section_lidar_sensor(self):
        sec = _Section(
            "Лидар · сенсор",
            "Виртуальный 3D-лидар стоит В КАМЕРЕ и наклоняется вместе с ней, "
            "но поле зрения у него СВОЁ: он видит и то, что позади камеры, и "
            "бьёт лучом во всю видимую геометрию сцены — груз, кузов, насыпь, "
            "ткань, подложку, окружение. Промах (небо) возврата не даёт.",
        )
        lid = self.config["lidar"]

        self.lbl_lidar_backend = _label("", size=12, color=COLOR_TEXT_MUTED,
                                        mono=True, wrap=True)
        sec.add(self.lbl_lidar_backend)

        self.grp_lid_budget = QButtonGroup(self)
        self.rb_lid_time = _radio("Кадр сенсора (время развёртки)",
                                  lid["budget"] == "time")
        self.rb_lid_points = _radio("Заданное число точек",
                                    lid["budget"] != "time")
        for btn in (self.rb_lid_time, self.rb_lid_points):
            self.grp_lid_budget.addButton(btn)
            btn.toggled.connect(self._sync_enabled)
        sec.add_option(self.rb_lid_time,
                       "Отработать ровно столько секунд развёртки и отдать "
                       "все возвраты, что получились, — так выглядит кадр "
                       "живого сенсора: у JT128 за 0.1 с не бывает больше "
                       "115 200 точек. Пресеты ставят этот режим.")
        sec.add_option(self.rb_lid_points,
                       "Набрать случайное число ВОЗВРАТОВ из диапазона, "
                       "досылая лучи, пока облако не наберётся, — накопление "
                       "со статичного сенсора. Кольцевые сенсоры при этом "
                       "повторяют кадр за кадром.")

        self.spn_lid_time = _spin((0.001, 120.0), lid["scan_time_s"], 0.1,
                                  decimals=3, suffix=" с", width=88)
        self.spn_lid_time.valueChanged.connect(self._update_summary)
        sec.add_field(
            "Время развёртки",
            "Один кадр — 1/частоту: 0.1 с у JT128, Airy и Robin на 10 Гц. "
            "Больше — накопление нескольких кадров. У L2 кадра в этом смысле "
            "нет: за 1 с меридианы ложатся через ~0.83° на горизонте, за "
            "10 с — через 0.08°.",
            self.spn_lid_time,
        )

        self.spn_lid_min = _int_spin((1000, 20000000), lid["points_min"],
                                     width=94)
        self.spn_lid_max = _int_spin((1000, 20000000), lid["points_max"],
                                     width=94)
        for spin in (self.spn_lid_min, self.spn_lid_max):
            spin.setSingleStep(25000)
            spin.setGroupSeparatorShown(True)
        self.spn_lid_min.valueChanged.connect(
            lambda v: self._clamp_order(self.spn_lid_min, self.spn_lid_max))
        self.spn_lid_max.valueChanged.connect(
            lambda v: self._clamp_order(self.spn_lid_min, self.spn_lid_max))
        sec.add_field(
            "Точек в облаке",
            "Число ВОЗВРАТОВ в кадре выбирается случайно внутри диапазона — "
            "у настоящего сенсора оно тоже плавает от кадра к кадру. Лучей "
            "выпускается больше: те, что ушли в небо, точек не дают.",
            self.spn_lid_min, _label("…", size=12, color=COLOR_TEXT_MUTED),
            self.spn_lid_max,
        )

        self.spn_lid_acc = _spin((0.0, 500.0), lid["accuracy_mm"], 0.5,
                                 decimals=2, suffix=" мм", width=88)
        sec.add_field(
            "Точность дальности",
            "Паспортный разброс дальномера, ±. Считается ТРЕМЯ сигмами "
            "гауссова шума: почти все возвраты укладываются в указанное "
            "значение, единицы — чуть дальше, как в жизни. Паспортное "
            "«1 см @1σ» здесь — 30 мм.",
            self.spn_lid_acc,
        )

        self.spn_lid_fov_h = _spin((1.0, 360.0), lid["fov_h_deg"], 10.0,
                                   decimals=1, suffix="°", width=88)
        self.spn_lid_fov_v = _spin((1.0, 360.0), lid["fov_v_deg"], 5.0,
                                   decimals=1, suffix="°", width=88)
        sec.add_field(
            "Обзор по азимуту",
            "360° — сенсор кругового обзора: в облако попадает и то, что "
            "камера не видит. Меньше — секторный лидар (вырезка по азимуту, "
            "как Azimuth FOV у HESAI). У розетки и растра не применяется: "
            "их ширину задаёт сама развёртка.",
            self.spn_lid_fov_h,
        )
        sec.add_field(
            "Обзор по вертикали",
            "У зеркала (L2) — угол места от горизонта до зенита: 90° в "
            "обычном режиме, 96° в режиме NEGA (до −6°), 180° — полная "
            "сфера. У конуса — полная высота полосы вокруг горизонта "
            "сенсора, у розетки — раствор конуса (360° — полная сфера), у "
            "равномерного многолучевого — разлёт каналов. У таблиц JT128, "
            "Airy и Robin углы свои.",
            self.spn_lid_fov_v,
        )

        self.spn_lid_rmin = _spin((0.0, 1000.0), lid["min_range_m"], 0.05,
                                  decimals=2, suffix=" м", width=88)
        self.spn_lid_rmax = _spin((0.1, 10000.0), lid["max_range_m"], 5.0,
                                  decimals=1, suffix=" м", width=88)
        sec.add_field(
            "Дальность",
            "Ближе минимума и дальше максимума возвратов нет. Максимум "
            "заодно отсекает небосвод и дальнюю бутафорию сцены.",
            self.spn_lid_rmin, _label("…", size=12, color=COLOR_TEXT_MUTED),
            self.spn_lid_rmax,
        )
        return sec

    def _section_lidar_pattern(self):
        sec = _Section(
            "Лидар · развёртка",
            "Как луч обходит поле зрения. Часть полей принадлежит только "
            "одной механике — лишние гаснут сами.",
        )
        lid = self.config["lidar"]

        self.grp_lid_pattern = QButtonGroup(self)
        self.rb_lid_pattern = {}
        specs = [
            ("mirror", "Зеркало (Unitree L2)",
             "Зеркало ведёт луч по большому кругу через зенит (216 Гц), "
             "голова медленно поворачивает его плоскость (5.55 Гц). Меридианы "
             "сходятся в зенит — плотность растёт к нему как 1/cos угла "
             "места; узор не повторяется."),
            ("multibeam", "Многолучевой (кольца)",
             "Каналы с фиксированными углами места на вращающейся голове: "
             "облако — кольца. Углы из таблицы паспорта (JT128, Airy) или "
             "равномерно. Шаг по азимуту следует из частот: отсчёты / "
             "(кадров × каналов)."),
            ("raster", "Растр полосами (Robin W1G)",
             "Направленный сенсор: линейка каналов отражается от "
             "многогранника, и каждая грань кладёт свою изогнутую полосу "
             "линий — четыре полосы по 48 линий одна под другой."),
            ("rosette", "Розетка (Livox)",
             "Два встречно вращающихся клина рисуют окружности, "
             "стягивающиеся к оси сенсора — точки гуще всего там, куда он "
             "смотрит. Сенсор конусный, кругового обзора не даёт."),
            ("spin", "Вращение + конус",
             "Голова крутится вокруг оси сенсора, быстрый элемент гоняет луч "
             "по конусу вокруг её направления. Раньше подавалась как "
             "механика L2, но руководство L2 описывает зеркало — оставлена "
             "для старых конфигов и как отдельная схема."),
        ]
        for key, title, hint in specs:
            btn = _radio(title, lid["pattern"] == key)
            self.grp_lid_pattern.addButton(btn)
            btn.toggled.connect(self._on_lidar_pattern_changed)
            self.rb_lid_pattern[key] = btn
            sec.add_option(btn, hint)
        # Старые имена: на них завязан остальной код диалога.
        self.rb_lid_rosette = self.rb_lid_pattern["rosette"]
        self.rb_lid_spin = self.rb_lid_pattern["spin"]

        self.cmb_lid_layout = QComboBox()
        self.cmb_lid_layout.setFixedHeight(30)
        self.cmb_lid_layout.setCursor(Qt.CursorShape.PointingHandCursor)
        self._fill_lidar_layouts(lid["pattern"], lid["layout"])
        self.cmb_lid_layout.currentIndexChanged.connect(
            self._on_lidar_layout_changed)
        wrap = QVBoxLayout()
        wrap.setSpacing(2)
        wrap.addWidget(_label("Раскладка лучей"))
        wrap.addWidget(self.cmb_lid_layout)
        wrap.addWidget(_hint(
            "Для многолучевого — таблица каналов из паспорта или равномерная "
            "сетка по полям ниже; растр пока один — полосы Robin W1G."))
        sec.add(wrap)

        self.spn_lid_channels = _int_spin((1, 512), lid["channels"], width=88)
        self.spn_lid_elev_min = _spin((-90.0, 90.0), lid["elev_min_deg"], 1.0,
                                      decimals=1, suffix="°", width=88)
        sec.add_field(
            "Каналов",
            "Только для равномерной раскладки: столько колец, разложенных "
            "через равные углы от нижнего угла места на «обзор по вертикали».",
            self.spn_lid_channels,
        )
        sec.add_field(
            "Нижний угол места",
            "Угол места самого нижнего канала равномерной раскладки. "
            "−15° и 30° обзора — классический 16-канальник ±15°.",
            self.spn_lid_elev_min,
        )

        self.spn_lid_bias = _spin((0.05, 8.0), lid["center_bias"], 0.05,
                                  decimals=2, width=88)
        sec.add_field(
            "Сгущение к центру",
            "Розетка: самые мелкие окружности ложатся на ось сенсора, поэтому "
            "в центре точек и так гуще всего. 1.00 — честная физика розетки, "
            "больше единицы дополнительно стягивает точки к оси, меньше — "
            "растаскивает к краю.",
            self.spn_lid_bias,
        )

        self.spn_lid_circle = _spin((8.0, 100000.0), lid["beams_per_circle"],
                                    100.0, decimals=0, width=88)
        self.spn_lid_ratio = _spin((0.01, 4.0), lid["circle_ratio"], 0.01,
                                   decimals=3, width=88)
        sec.add_field(
            "Лучей на окружность",
            "Шаг развёртки: сколько лучей приходится на один оборот клина. "
            "Меньше — реже точки вдоль самой траектории, крупнее рисунок.",
            self.spn_lid_circle,
        )
        sec.add_field(
            "Отношение клиньев",
            "Скорость второго клина к первому. Иррациональное отношение "
            "(0.618 — золотое) не даёт траектории замкнуться: обороты не "
            "ложатся в те же борозды, развёртка непериодическая. Круглые "
            "дроби диалог сам чуть сдвигает.",
            self.spn_lid_ratio,
        )

        self.spn_lid_spin_hz = _spin((0.01, 1000.0), lid["spin_hz"], 0.05,
                                     decimals=2, suffix=" Гц", width=88)
        self.spn_lid_vert_hz = _spin((0.01, 100000.0), lid["vertical_hz"],
                                     1.0, decimals=1, suffix=" Гц", width=88)
        self.spn_lid_rate = _int_spin((100, 100000000), int(lid["point_rate"]),
                                      width=94)
        self.spn_lid_rate.setSingleStep(1000)
        self.spn_lid_rate.setGroupSeparatorShown(True)
        sec.add_field(
            "Оборотов / кадров в секунду",
            "Голова L2 — 5.55 Гц. У кольцевых и растровых — частота кадров: "
            "10 Гц, на 20 Гц при тех же отсчётах шаг по азимуту вдвое "
            "крупнее (у JT128 0.4° → 0.8°).",
            self.spn_lid_spin_hz,
        )
        sec.add_field(
            "Вертикальная развёртка",
            "Зеркало и конус: взмахов в секунду, у L2 — 216 Гц, то есть 38.9 "
            "взмаха на оборот головы. Отношение НЕЦЕЛОЕ, поэтому каждый "
            "следующий оборот кладёт взмахи в промежутки предыдущего; "
            "круглое отношение диалог сам чуть сдвигает.",
            self.spn_lid_vert_hz,
        )
        sec.add_field(
            "Отсчётов в секунду",
            "Частота дальномера по паспорту: L2 — 128 000 (полезных ~64 000, "
            "остальное приходится на основание), JT128 — 1 152 000, Airy — "
            "856 320, Robin — 1 280 000. Вместе с частотой задаёт шаг точек "
            "и время каждой из них.",
            self.spn_lid_rate,
        )
        return sec

    def _section_lidar_output(self):
        sec = _Section(
            "Лидар · шум и вывод",
            "Что портит идеальное облако и в каком виде оно ложится в файл.",
        )
        lid = self.config["lidar"]

        self.spn_lid_jit = _spin((0.0, 5.0), lid["jitter_deg"], 0.01,
                                 decimals=3, suffix="°", width=88)
        sec.add_field(
            "Дрожание луча",
            "Угловая неровность развёртки: люфт привода, дрожание клиньев, "
            "погрешность энкодера. Без неё траектория идеально гладкая, и "
            "сеть выучивает саму развёртку вместо формы груза.",
            self.spn_lid_jit,
        )

        self.spn_lid_drop = _spin((0.0, 90.0), lid["dropout_pct"], 0.5,
                                  decimals=1, suffix="%", width=88)
        sec.add_field(
            "Потери возвратов",
            "Доля потерянных точек. На скользящих углах теряется кратно "
            "больше — отсюда характерные прорехи на бортах и на дальнем "
            "скате насыпи.",
            self.spn_lid_drop,
        )

        self.spn_lid_sys = _spin((0.0, 500.0), lid["bias_mm"], 1.0,
                                 decimals=1, suffix=" мм", width=88)
        sec.add_field(
            "Систематика дальности",
            "Паспортная «точность ±X» — смещение, постоянное в пределах "
            "кадра: у многоканальных сенсоров своё у каждого кольца (кольца "
            "чуть разъезжаются по дальности), у остальных одно на кадр. "
            "Тоже три сигмы; у Robin ±2 см.",
            self.spn_lid_sys,
        )

        self.grp_lid_frame = QButtonGroup(self)
        self.rb_lid_sensor = _radio("Система сенсора",
                                    lid["frame"] == "sensor")
        self.rb_lid_native = _radio("Оси производителя",
                                    lid["frame"] == "native")
        self.rb_lid_world = _radio("Мировая система",
                                   lid["frame"] == "world")
        for btn in (self.rb_lid_sensor, self.rb_lid_native,
                    self.rb_lid_world):
            self.grp_lid_frame.addButton(btn)
        sec.add_option(self.rb_lid_sensor,
                       "Координаты относительно сенсора (x — вправо, y — "
                       "вперёд, нулевой азимут, z — вверх, ось вращения). "
                       "Поза сенсора пишется в json, поэтому облако всегда "
                       "можно перевести в мир.")
        sec.add_option(self.rb_lid_native,
                       "Те же точки в осях драйвера выбранного сенсора: L2 и "
                       "Airy — x вперёд, y влево; JT128 — x вправо, y вперёд; "
                       "Robin — x вверх, y вправо, z вперёд. Облако ложится "
                       "на живую запись без перестановок. У своего сенсора — "
                       "как система сенсора.")
        sec.add_option(self.rb_lid_world,
                       "Координаты сразу в мировой системе сцены: удобно "
                       "сравнивать облако с исходной геометрией и считать "
                       "объём.")

        self.chk_lid_traj = _check("Точки строго по траектории",
                                   lid.get("trajectory", False))
        self.chk_lid_traj.toggled.connect(self._refresh_lidar_passport)
        sec.add_option(self.chk_lid_traj,
                       "Зеркало, конус, розетка: идти по кривой развёртки "
                       "подряд, с настоящими частотами — видно линии "
                       "сканирования. Без галочки фазы случайны: та же "
                       "плотность, но без ниток, как у облака, копившегося "
                       "минутами на дрожащей платформе. Кольца и растр: "
                       "выстрел привязан к углу, и кадры повторяются точка "
                       "в точку (HESAI по умолчанию); без галочки выстрел по "
                       "времени, и сетка азимутов от кадра к кадру "
                       "сдвигается (RoboSense).")

        self.chk_lid_color = _check("Цвет классов в точках",
                                    lid.get("color", True))
        sec.add_option(self.chk_lid_color,
                       "Каждая точка получает rgb класса из палитры "
                       "сегментации — облако открывается глазами в любом "
                       "вьюере. Числовая метка класса пишется всегда, номер "
                       "кольца (ring) — у многолучевых и растровых.")
        self.chk_lid_binary = _check("Двоичный ply",
                                     lid.get("binary", True))
        sec.add_option(self.chk_lid_binary,
                       "Миллион точек в тексте — это ~40 МБ и секунды на "
                       "запись. Снимайте галочку только чтобы заглянуть в "
                       "файл глазами.")
        return sec

    # -- Лидар: пресеты -------------------------------------------------
    def _lidar_preset(self):
        return self.cmb_lid_preset.currentData() or lidar_presets.CUSTOM

    def _lidar_pattern(self):
        for key, btn in self.rb_lid_pattern.items():
            if btn.isChecked():
                return key
        return "spin"

    def _fill_lidar_layouts(self, pattern, current):
        """Список раскладок — только тех, что подходят развёртке."""
        combo = self.cmb_lid_layout
        combo.blockSignals(True)
        combo.clear()
        names = lidar_presets.layouts_for(pattern)
        for name in names:
            combo.addItem(lidar_presets.LAYOUTS[name]["title"], name)
        if not names:
            combo.addItem("— у этой развёртки каналов нет", "uniform")
        index = combo.findData(current)
        combo.setCurrentIndex(max(0, index))
        combo.setEnabled(bool(names))
        combo.blockSignals(False)

    def _lidar_widgets(self):
        """Ключ настроек -> спинбокс; остальное (развёртка, раскладка,
        режим, траектория) ставится отдельно."""
        return {
            "accuracy_mm": self.spn_lid_acc,
            "bias_mm": self.spn_lid_sys,
            "fov_h_deg": self.spn_lid_fov_h,
            "fov_v_deg": self.spn_lid_fov_v,
            "min_range_m": self.spn_lid_rmin,
            "max_range_m": self.spn_lid_rmax,
            "spin_hz": self.spn_lid_spin_hz,
            "vertical_hz": self.spn_lid_vert_hz,
            "point_rate": self.spn_lid_rate,
            "jitter_deg": self.spn_lid_jit,
            "dropout_pct": self.spn_lid_drop,
            "scan_time_s": self.spn_lid_time,
            "mount_pitch_deg": self.spn_lid_mount,
            "channels": self.spn_lid_channels,
            "elev_min_deg": self.spn_lid_elev_min,
            "center_bias": self.spn_lid_bias,
            "beams_per_circle": self.spn_lid_circle,
            "circle_ratio": self.spn_lid_ratio,
        }

    def _apply_lidar_preset(self, name):
        """Разложить паспорт по полям. Сигналы полей глушатся, иначе каждое
        поле по пути успело бы пересчитать подписи и сбросить пресет."""
        values = lidar_presets.preset_settings(name)
        if not values:
            return
        widgets = self._lidar_widgets()
        touched = list(widgets.values()) + list(self.rb_lid_pattern.values()) \
            + [self.rb_lid_time, self.rb_lid_points, self.chk_lid_traj,
               self.cmb_lid_layout]
        for widget in touched:
            widget.blockSignals(True)
        try:
            for key, value in values.items():
                spin = widgets.get(key)
                if spin is None:
                    continue
                spin.setValue(int(value) if isinstance(spin, QSpinBox)
                              else float(value))
            pattern = values.get("pattern", self._lidar_pattern())
            self.rb_lid_pattern[pattern].setChecked(True)
            self._fill_lidar_layouts(pattern, values.get("layout", "uniform"))
            if "budget" in values:
                (self.rb_lid_time if values["budget"] == "time"
                 else self.rb_lid_points).setChecked(True)
            if "trajectory" in values:
                self.chk_lid_traj.setChecked(bool(values["trajectory"]))
        finally:
            for widget in touched:
                widget.blockSignals(False)
        self._sync_enabled()

    def _on_lidar_preset(self, _index=None):
        if not self._ready:
            return
        name = self._lidar_preset()
        if name != lidar_presets.CUSTOM:
            self._apply_lidar_preset(name)
        self._sync_enabled()

    def _on_lidar_pattern_changed(self, checked=True):
        # toggled приходит дважды — от гаснущей кнопки и от зажжённой;
        # работать есть смысл один раз.
        if not checked or not self._ready:
            return
        pattern = self._lidar_pattern()
        self._fill_lidar_layouts(pattern, self.cmb_lid_layout.currentData())
        self._drop_preset_if_other_sensor()
        self._sync_enabled()

    def _on_lidar_layout_changed(self, _index=None):
        if not self._ready:
            return
        self._drop_preset_if_other_sensor()
        self._sync_enabled()

    def _drop_preset_if_other_sensor(self):
        """Другая развёртка или раскладка — это уже ДРУГОЙ сенсор, а не
        пресет с подкрученным шумом: пресет сбрасывается в «свой»."""
        values = lidar_presets.preset_settings(self._lidar_preset())
        if not values:
            return
        if (values.get("pattern") != self._lidar_pattern()
                or values.get("layout", "uniform")
                != (self.cmb_lid_layout.currentData() or "uniform")):
            self.cmb_lid_preset.blockSignals(True)
            self.cmb_lid_preset.setCurrentIndex(
                max(0, self.cmb_lid_preset.findData(lidar_presets.CUSTOM)))
            self.cmb_lid_preset.blockSignals(False)

    def _refresh_lidar_passport(self, *_):
        if not self._ready or not hasattr(self, "lbl_lid_passport"):
            return
        name = self._lidar_preset()
        spec = lidar_presets.PRESETS.get(name)
        if spec is None:
            self.lbl_lid_passport.setText(
                "Все поля — вручную. Чтобы начать от реального сенсора, "
                "выберите пресет: он разложит по полям его паспорт, а "
                "развёртку и раскладку лучей возьмёт из документации.")
            self.lbl_lid_diff.setText("")
            self.btn_lid_reapply.setVisible(False)
            self._sync_nav()
            return
        self.lbl_lid_passport.setText(spec["summary"])
        lid = self._collect(validate=False)["lidar"]
        lid["preset"] = name
        changed = lidar_presets.preset_diff(lid)
        self.btn_lid_reapply.setVisible(bool(changed))
        self.lbl_lid_diff.setText(
            "Отличается от паспорта: " + ", ".join(
                lidar_presets.SETTING_LABELS[k] for k in changed)
            if changed else "")
        self._sync_nav()

    # ------------------------------------------------------------------
    # Реакция на изменения
    # ------------------------------------------------------------------
    @staticmethod
    def _clamp_order(low_spin, high_spin):
        """Верхняя граница диапазона не может опуститься ниже нижней."""
        if high_spin.value() < low_spin.value():
            high_spin.blockSignals(True)
            high_spin.setValue(low_spin.value())
            high_spin.blockSignals(False)

    @staticmethod
    def _clamp_pair(changed, other, value):
        """Две доли не могут в сумме превышать 100% — подрезаем соседа."""
        try:
            if int(value) + int(other.value()) > 100:
                other.blockSignals(True)
                other.setValue(max(0, 100 - int(value)))
                other.blockSignals(False)
        except Exception:
            pass

    def _on_outputs_changed(self):
        self._sync_enabled()
        self._update_summary()

    def _sync_enabled(self):
        if not self._ready:
            return
        depth_on = self.chk_out["depth"].isChecked()
        seg_on = self.chk_out["segmentation"].isChecked()
        color_on = self.chk_out["color"].isChecked()
        lidar_on = self.chk_out["lidar"].isChecked()

        for widget in (self.depth_canvas, self.depth_legend,
                       self.lbl_grad_meters, self.rb_depth_gray,
                       self.rb_depth_rainbow, self.spn_grad_a, self.spn_grad_b,
                       self.spn_near, self.spn_far):
            widget.setEnabled(depth_on)
        for swatch in self._swatches.values():
            swatch.setEnabled(seg_on)

        for widget in (self.cmb_lid_preset, self.spn_lid_mount,
                       self.btn_lid_reapply, self.rb_lid_time,
                       self.rb_lid_points, self.spn_lid_acc,
                       self.spn_lid_rmin, self.spn_lid_rmax,
                       self.spn_lid_jit, self.spn_lid_drop, self.spn_lid_sys,
                       self.spn_lid_rate, *self.rb_lid_pattern.values(),
                       self.rb_lid_sensor, self.rb_lid_native,
                       self.rb_lid_world, self.chk_lid_traj,
                       self.chk_lid_color, self.chk_lid_binary):
            widget.setEnabled(lidar_on)
        # Параметры развёртки принадлежат разным механикам: клинья розетке,
        # взмахи зеркалу и конусу, каналы равномерной раскладке. Гасим то,
        # что сейчас ни на что не влияет.
        pattern = self._lidar_pattern()
        layout = self.cmb_lid_layout.currentData() or "uniform"
        uniform_rings = pattern == "multibeam" and layout == "uniform"
        by_time = self.rb_lid_time.isChecked()
        relevant = {
            self.spn_lid_time: by_time,
            self.spn_lid_min: not by_time,
            self.spn_lid_max: not by_time,
            # Обзор по азимуту осмыслен только у вращающейся головы: у
            # розетки это конус вокруг оси, у растра ширина — от полос.
            self.spn_lid_fov_h: pattern in ("spin", "mirror", "multibeam"),
            self.spn_lid_fov_v: (pattern in ("rosette", "spin", "mirror")
                                 or uniform_rings),
            self.cmb_lid_layout: pattern in ("multibeam", "raster"),
            self.spn_lid_channels: uniform_rings,
            self.spn_lid_elev_min: uniform_rings,
            self.spn_lid_bias: pattern == "rosette",
            self.spn_lid_circle: pattern == "rosette",
            self.spn_lid_ratio: pattern == "rosette",
            self.spn_lid_spin_hz: pattern != "rosette",
            self.spn_lid_vert_hz: pattern in ("spin", "mirror"),
        }
        for widget, on in relevant.items():
            widget.setEnabled(lidar_on and on)
        if lidar_on:
            self._refresh_lidar_backend()
        else:
            self.lbl_lidar_backend.setText("")
        self._refresh_lidar_passport()

        variants_on = self.rb_cam_variants.isChecked()
        for box in self.chk_var.values():
            box.setEnabled(variants_on)
        self.spn_samples.setEnabled(self.rb_cam_random.isChecked())
        moving = not self.rb_cam_fixed.isChecked()
        self.spn_angle.setEnabled(moving)
        self.spn_offset.setEnabled(moving)

        cycle_on = self.rb_light_cycle.isChecked()
        for box in self.chk_light.values():
            box.setEnabled(cycle_on)

        self.spn_cloth_p.setEnabled(self.chk_cloth.isChecked())
        # Замена фона живёт только на цветном кадре: без него опция ничего
        # не делает.
        self.chk_bg.setEnabled(color_on)

        # Потолок и доли крайних случаев работают только в случайном режиме:
        # линейный рост доводит объём ровно до паспортного максимума.
        random_vol = self.rb_vol_random.isChecked()
        for spin in (self.spn_full, self.spn_empty, self.spn_ceiling):
            spin.setEnabled(random_vol)

        self._sync_nav()

        if not (color_on or depth_on or seg_on):
            self.lbl_out_warn.setText(
                "Выберите хотя бы один файл — иначе кадр рендерится впустую.")
        else:
            self.lbl_out_warn.setText("")
        self._update_summary()

    def _sync_nav(self):
        """Подписи страниц показывают, что сейчас реально снимается.

        Раньше про выключенную глубину можно было узнать, только пролистав
        до её полей. Теперь это видно прямо в списке разделов.
        """
        if not getattr(self, "_nav_buttons", None):
            return
        states = {
            "depth": self.chk_out["depth"].isChecked(),
            "segmentation": self.chk_out["segmentation"].isChecked(),
            "lidar": self.chk_out["lidar"].isChecked(),
        }
        for key, on in states.items():
            btn = self._nav_buttons.get(key)
            if btn is None:
                continue
            text = self._nav_subtitles[key] if on else "выход выключен"
            if key == "lidar" and on:
                # Какой сенсор снимает и сколько — видно прямо из списка.
                text = lidar_presets.preset_short(self._lidar_preset())
                if self.rb_lid_time.isChecked():
                    text += f" · {self.spn_lid_time.value():g} с"
                else:
                    text += (f" · {self.spn_lid_min.value() // 1000}–"
                             f"{self.spn_lid_max.value() // 1000} тыс. точек")
            btn.set_subtitle(text)

    def _refresh_lidar_backend(self):
        """Чем будем трассировать. Считается ЛЕНИВО и один раз.

        Определение бэкенда тянет за собой импорт Warp (секунда и печать в
        консоль), поэтому его нельзя делать при сборке диалога: пользователь,
        который лидар не включал, платить за это не должен.
        """
        if getattr(self, "_lidar_backend", None) is not None:
            return
        try:
            from src.rendering.lidar_scanner import backend_name
            name = backend_name()
        except Exception as exc:              # noqa: BLE001
            name = None
            print(f"[Dataset] бэкенд лидара не определён: {exc}")
        self._lidar_backend = name or "нет"
        if name == "warp-cuda":
            text = "трассировка: NVIDIA Warp (CUDA) — миллион лучей за кадр"
        elif name == "embree":
            text = "трассировка: Embree на CPU (~1 с на миллион лучей)"
        elif name == "warp-cpu":
            text = ("трассировка: Warp на CPU — около 15 с на миллион лучей; "
                    "поставьте embreex, если нет CUDA")
        else:
            text = ("нечем трассировать: нет ни warp-lang, ни embreex — "
                    "облако точек сниматься не будет")
        self.lbl_lidar_backend.setText(text)

    def _update_summary(self):
        if not self._ready:
            return
        cfg = self._collect(validate=False)
        per_fill = dscfg.frames_per_fill(cfg)
        total = dscfg.total_frames(cfg)
        files = len(dscfg.output_list(cfg))
        self.lbl_frames.setText(
            f"{per_fill} кадр(ов) с наполнения → {total} кадров всего")
        self.lbl_summary.setText(f"{total} кадров · {files} файла на кадр")
        if getattr(self, "_nav_buttons", None):
            self._nav_buttons["scope"].set_subtitle(
                f"{total} кадров · {files} файла")
        if hasattr(self, "lbl_lidar_backend") and \
                self.chk_out["lidar"].isChecked():
            self._refresh_lidar_backend()
        can_start = files > 0 and total > 0
        if hasattr(self, "btn_start"):
            self.btn_start.setEnabled(can_start)
        if hasattr(self, "lbl_footer_hint"):
            self.lbl_footer_hint.setText(
                "Съёмка блокирует окно до конца прогона; прогресс — на "
                "кнопке «Снять» во вкладке «Датасет»."
                if can_start else ""
            )

    def _tick_preview(self):
        if not self._ready:
            return
        # Чтение буфера глубины стоит кадра; на других страницах превью всё
        # равно не видно, поэтому там таймер не делает ничего.
        if hasattr(self, "stack") and \
                self.stack.currentIndex() != getattr(self, "_depth_page", -1):
            return
        grayscale = self.rb_depth_gray.isChecked()

        strip = gradient_strip_qimage(
            max(1, self.depth_legend.width()), 10, grayscale)
        if strip is not None:
            self.depth_legend.setPixmap(QPixmap.fromImage(strip))

        far = float(self.spn_far.value())
        self.lbl_grad_meters.setText(
            f"шкала ≈ {self.spn_grad_a.value() * far:.2f} – "
            f"{self.spn_grad_b.value() * far:.2f} м от камеры"
        )

        if not self.chk_out["depth"].isChecked():
            self.depth_canvas.setText("Карта глубины выключена")
            self.depth_canvas.setPixmap(QPixmap())
            return

        dr = getattr(self._panda_app, "depth_renderer", None) \
            if self._panda_app is not None else None
        if dr is None:
            self.depth_canvas.setText("Рендер глубины недоступен")
            return

        width = max(160, self.depth_canvas.width())
        img = depth_to_qimage(
            dr, width, int(width * 9 / 16),
            near=self.spn_near.value(),
            far=self.spn_far.value(),
            grad_start=self.spn_grad_a.value(),
            grad_end=self.spn_grad_b.value(),
            grayscale=grayscale,
        )
        if img is None:
            self.depth_canvas.setText("Ожидание кадра глубины…")
            return
        pix = QPixmap.fromImage(img).scaled(
            self.depth_canvas.width(), self.depth_canvas.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.depth_canvas.setPixmap(pix)

    def _on_take_depth_from_live(self):
        dr = getattr(self._panda_app, "depth_renderer", None) \
            if self._panda_app is not None else None
        if dr is None:
            return
        live = dr.capture_settings() if hasattr(dr, "capture_settings") else {}
        for spin, key in ((self.spn_near, "near"), (self.spn_far, "far"),
                          (self.spn_grad_a, "grad_start"),
                          (self.spn_grad_b, "grad_end")):
            value = live.get(key)
            if value is not None:
                spin.setValue(float(value))
        self._tick_preview()

    def _on_browse(self):
        start = self.edt_out.text().strip() or dscfg.PROJECT_ROOT
        if not os.path.isabs(start):
            start = os.path.join(dscfg.PROJECT_ROOT, start)
        chosen = QFileDialog.getExistingDirectory(
            self, "Каталог для датасета", start)
        if not chosen:
            return
        # Путь внутри проекта показываем относительным — так конфиг остаётся
        # переносимым между машинами.
        try:
            rel = os.path.relpath(chosen, dscfg.PROJECT_ROOT)
            if not rel.startswith(".."):
                chosen = rel.replace("\\", "/")
        except ValueError:
            pass
        self.edt_out.setText(chosen)

    def _on_reset_palette(self):
        try:
            from src.rendering.segmentation_renderer import (
                DEFAULT_SEG_COLORS, DEFAULT_SEG_BACKGROUND,
            )
        except Exception:
            return
        base = {"background": tuple(DEFAULT_SEG_BACKGROUND)}
        base.update({k: tuple(v) for k, v in DEFAULT_SEG_COLORS.items()})
        for key, swatch in self._swatches.items():
            if key in base:
                swatch.set_rgb(base[key])

    def _on_reset(self):
        self.config = dscfg.defaults()
        self.action = "reset"
        self.accept()

    # ------------------------------------------------------------------
    # Сбор результата
    # ------------------------------------------------------------------
    def _collect(self, validate=True) -> dict:
        cam_mode = ("fixed" if self.rb_cam_fixed.isChecked()
                    else "random" if self.rb_cam_random.isChecked()
                    else "variants")
        light_mode = ("overhead" if self.rb_light_overhead.isChecked()
                      else "current" if self.rb_light_current.isChecked()
                      else "cycle")
        cfg = {
            "count": int(self.spn_count.value()),
            "output_dir": self.edt_out.text().strip(),
            "outputs": {k: box.isChecked()
                        for k, box in self.chk_out.items()},
            "volume": {
                "mode": ("random" if self.rb_vol_random.isChecked()
                         else "ramp"),
                "full_pct": float(self.spn_full.value()),
                "empty_pct": float(self.spn_empty.value()),
                "ceiling_k": float(self.spn_ceiling.value()),
            },
            "camera": {
                "mode": cam_mode,
                "angle_deg": float(self.spn_angle.value()),
                "offset_m": float(self.spn_offset.value()),
                "samples": int(self.spn_samples.value()),
                "variants": {k: box.isChecked()
                             for k, box in self.chk_var.items()},
            },
            "lighting": {
                "mode": light_mode,
                "cycle": {k: box.isChecked()
                          for k, box in self.chk_light.items()},
            },
            "scene": {
                "cloth": self.chk_cloth.isChecked(),
                "cloth_probability": float(self.spn_cloth_p.value()),
                "random_background": self.chk_bg.isChecked(),
            },
            "depth": {
                "grayscale": self.rb_depth_gray.isChecked(),
                "near": float(self.spn_near.value()),
                "far": float(self.spn_far.value()),
                "grad_start": float(self.spn_grad_a.value()),
                "grad_end": float(self.spn_grad_b.value()),
            },
            "segmentation": {
                "palette": {k: list(s.rgb())
                            for k, s in self._swatches.items()},
            },
            "lidar": {
                "preset": self._lidar_preset(),
                "budget": "time" if self.rb_lid_time.isChecked() else "points",
                "scan_time_s": float(self.spn_lid_time.value()),
                "points_min": int(self.spn_lid_min.value()),
                "points_max": int(self.spn_lid_max.value()),
                "accuracy_mm": float(self.spn_lid_acc.value()),
                "bias_mm": float(self.spn_lid_sys.value()),
                "pattern": self._lidar_pattern(),
                "layout": self.cmb_lid_layout.currentData() or "uniform",
                "channels": int(self.spn_lid_channels.value()),
                "elev_min_deg": float(self.spn_lid_elev_min.value()),
                "mount_pitch_deg": float(self.spn_lid_mount.value()),
                "fov_h_deg": float(self.spn_lid_fov_h.value()),
                "fov_v_deg": float(self.spn_lid_fov_v.value()),
                "spin_hz": float(self.spn_lid_spin_hz.value()),
                "vertical_hz": float(self.spn_lid_vert_hz.value()),
                "point_rate": float(self.spn_lid_rate.value()),
                "min_range_m": float(self.spn_lid_rmin.value()),
                "max_range_m": float(self.spn_lid_rmax.value()),
                "center_bias": float(self.spn_lid_bias.value()),
                "jitter_deg": float(self.spn_lid_jit.value()),
                "dropout_pct": float(self.spn_lid_drop.value()),
                "beams_per_circle": float(self.spn_lid_circle.value()),
                "circle_ratio": float(self.spn_lid_ratio.value()),
                "frame": ("world" if self.rb_lid_world.isChecked()
                          else "native" if self.rb_lid_native.isChecked()
                          else "sensor"),
                "trajectory": self.chk_lid_traj.isChecked(),
                "binary": self.chk_lid_binary.isChecked(),
                "color": self.chk_lid_color.isChecked(),
            },
        }
        return dscfg.normalize(cfg) if validate else cfg

    def _finish(self, action):
        self.config = self._collect()
        self.action = action
        self.accept()

    # ------------------------------------------------------------------
    # Жизненный цикл
    # ------------------------------------------------------------------
    # Ширина всего, что окружает колонки страницы: боковой список,
    # разделитель, поля карточки и полоса прокрутки. Считается один раз по
    # факту первой раскладки, до неё берётся эта оценка.
    CHROME_W = 283
    CHROME_H = 140

    def _fit_card(self, avail_w, avail_h):
        """Подобрать размер карточки под содержимое.

        Растягивать диалог на весь экран бессмысленно: колонки шире 560 px
        читаются плохо, и при пяти колонках половина карточки оставалась бы
        пустой. Поэтому перебираем варианты «сколько колонок», берём самый
        узкий, при котором ни одна страница не требует прокрутки, и уже под
        него подгоняем высоту.
        """
        pages = [self.stack.widget(i).widget()
                 for i in range(self.stack.count())]
        best = None
        for content_w in (440, 892, 1344, 1796):
            card_w = min(avail_w, content_w + self.CHROME_W)
            # +24 — запас на округления переноса подписей: без него страница
            # промахивается на десяток пикселей и получает полосу прокрутки
            # ради одной строки.
            need_h = max(page.ideal_height(card_w - self.CHROME_W)
                         for page in pages) + self.CHROME_H + 24
            best = (card_w, need_h)
            if need_h <= avail_h or card_w >= avail_w:
                break
        card_w, need_h = best
        self.card.setFixedSize(max(760, card_w),
                               max(520, min(avail_h, need_h)))

    def showEvent(self, event):
        parent = self.parentWidget()
        top = parent.window() if parent is not None else None
        if top is not None:
            geo = top.geometry()
            self.setGeometry(geo)
            max_w, max_h = self.CARD_MAX
            mar_w, mar_h = self.CARD_MARGIN
            self._avail = (min(max_w, max(760, geo.width() - mar_w)),
                           min(max_h, max(520, geo.height() - mar_h)))
            self._fit_card(*self._avail)
        super().showEvent(event)
        QTimer.singleShot(0, self._refit_card)
        QTimer.singleShot(0, self._tick_preview)

    def _refit_card(self):
        """Уточнить высоту по реальной раскладке.

        Оценка полей выше сделана до первого показа; когда страница уже
        разложена, ширину колонок и высоту обвязки можно измерить точно.
        """
        avail = getattr(self, "_avail", None)
        page = self.stack.currentWidget()
        if avail is None or page is None:
            return
        viewport = page.viewport().height()
        if viewport <= 0:
            return
        type(self).CHROME_W = max(120, self.card.width()
                                  - page.viewport().width())
        type(self).CHROME_H = max(60, self.card.height() - viewport)
        self._fit_card(*avail)

    def closeEvent(self, event):
        self._preview_timer.stop()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
            return
        # Enter в спинбоксе не должен запускать съёмку — она стоит слишком
        # дорого, чтобы стартовать от случайного нажатия.
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            keys = (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3, Qt.Key.Key_4,
                    Qt.Key.Key_5, Qt.Key.Key_6, Qt.Key.Key_7)
            if event.key() in keys:
                self._go_page(keys.index(event.key()))
                return
            if event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_PageDown):
                self._go_page(
                    (self.stack.currentIndex() + 1) % self.stack.count())
                return
            if event.key() in (Qt.Key.Key_Backtab, Qt.Key.Key_PageUp):
                self._go_page(
                    (self.stack.currentIndex() - 1) % self.stack.count())
                return
        super().keyPressEvent(event)
