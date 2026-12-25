"""The single Settings panel: a sidebar of sections on the left, the chosen one on the right.

Each section implements load(settings) / apply(settings) / reset_defaults(). The panel edits
a copy of the settings; Save applies every section and emits saved(Settings) with the
edited copy; Apply does the same without closing; Cancel discards changes not applied yet.
"Reset Section" resets only the visible section.
"""

from __future__ import annotations

import copy
import logging
import os
import threading
from html import escape

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..asr.deepgram import CONSOLE_URL as DEEPGRAM_CONSOLE_URL
from ..asr.deepgram import DeepgramClient, DeepgramError
from ..audio.capture import SourceState
from ..config import paths, secrets
from ..config.defaults import (
    APP_DISPLAY_NAME,
    ASR_ENGINE_DEEPGRAM,
    ASR_ENGINE_LOCAL,
    ASR_ENGINES,
    ASR_MODELS,
    DEEPGRAM_MODELS,
    DEEPSEEK_BASE_URL,
    DEFAULT_ASR_ENGINE,
    DEFAULT_ASR_MODEL,
    DEFAULT_DEEPGRAM_MODEL,
    DEFAULT_LLM_PROVIDER,
    HOTKEY_LABELS,
    LLM_CLAUDE,
    LLM_DEEPSEEK,
    LLM_GEMINI,
    SYSTEM_PROMPT,
)
from ..config.settings import (
    PROMPT_FIELDS,
    LlmSettings,
    Settings,
    clean_prompt_name,
    find_prompt,
    llm_model,
    new_prompt,
    normalize_prompts,
    unique_prompt_name,
)
from ..core import hotkeys as hk
from ..core.documents import FILE_FILTER, DocumentError, extract_text
from ..core.health import Status
from ..core.library import Entry, InterviewLibrary, LibraryError
from ..core.usage import (
    CLAUDE,
    DEEPGRAM,
    DEEPGRAM_PRICES,
    DEEPSEEK,
    GEMINI,
    UsageLog,
    deepgram_price_for,
)
from ..llm.context import user_message
from ..llm.errors import LlmError
from ..llm.providers import PROVIDERS, Endpoint, Provider, make_client
from . import icons
from .interview_viewer import InterviewViewer, show_in_folder
from .theme import COLORS, STATUS_COLORS
from .widgets.level_meter import LevelMeter
from .widgets.usage_chart import (
    SERIES,
    UsageChart,
    format_usd,
    series_cost,
    series_details,
)

log = logging.getLogger(__name__)

TOP_UP_URL = "https://platform.deepseek.com/top_up"


PANEL_DEFAULT = (880, 600)
PANEL_MIN = (760, 500)
FOOTER_BUTTON = (100, 34)
SECTION_RENAMES = {"System Prompt": "Prompts"}  # remembered last page from older versions


def form_grid() -> QGridLayout:
    """Two-column form (label | field) with the same spacing in every section."""
    grid = QGridLayout()
    grid.setColumnStretch(1, 1)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(10)
    grid.setColumnMinimumWidth(0, 150)
    return grid


def current_badge(tip: str) -> QWidget:
    """The accent "✓ Current" marker shown next to the selected item's name."""
    badge = QWidget()
    lay = QHBoxLayout(badge)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    check = QLabel()
    pm = QPixmap(icons.pixmap("check", "accent", 32))
    pm.setDevicePixelRatio(2.0)
    check.setPixmap(pm)
    text = QLabel("Current")
    text.setStyleSheet(f"color: {COLORS['accent']}")
    lay.addWidget(check)
    lay.addWidget(text)
    badge.setToolTip(tip)
    return badge


def choice_item(text: str, current: bool, tip: str) -> QListWidgetItem:
    """A row of a "pick one, set it as current" list: the current row is checked and bold."""
    item = QListWidgetItem(text)
    item.setSizeHint(QSize(0, 28))
    if current:
        item.setIcon(icons.icon("check", "accent"))
    else:
        blank = QPixmap(28, 28)  # keeps every row's text aligned
        blank.fill(Qt.GlobalColor.transparent)
        item.setIcon(QIcon(blank))
    font = item.font()
    font.setBold(current)
    item.setFont(font)
    item.setToolTip(tip)
    return item


class Section(QWidget):
    title = ""
    icon = "settings"
    expanding = False  # True: the section fills the page height (e.g. a text editor)
    resettable = True  # False: nothing to reset (the footer's Reset Section is disabled)
    reset_hint = "Restore the defaults of the section shown"  # Reset Section's tooltip
    problems_changed = Signal(bool)  # True = the section has an error the user must fix

    def load(self, settings: Settings) -> None: ...

    def apply(self, settings: Settings) -> None: ...

    def reset_defaults(self) -> None: ...


class _ProviderPage(QWidget):
    """One AI provider's own settings: its key, its model, Test Connection (and the balance,
    for DeepSeek). Built by ApiSection; the shared rows sit below the page stack."""

    def __init__(self, prov: Provider, test, toggle_key, validate, refresh_balance) -> None:
        super().__init__()
        self.provider = prov
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setColumnStretch(1, 1)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText(prov.key_hint)
        self.key_edit.textChanged.connect(validate)
        self.show_key = QPushButton()
        self.show_key.setCheckable(True)
        self.show_key.setObjectName("iconToggle")
        self.show_key.setIcon(icons.icon("eye", "muted"))
        self.show_key.setToolTip("Show the key")
        self.show_key.toggled.connect(lambda on: toggle_key(self, on))
        key_row = QHBoxLayout()
        key_row.addWidget(self.key_edit, 1)
        key_row.addWidget(self.show_key)
        self.key_problem = QLabel()
        self.key_problem.setStyleSheet(f"color: {STATUS_COLORS[Status.ERROR]}")
        self.key_problem.setWordWrap(True)
        self.key_problem.hide()
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.test_btn = QPushButton("Test Connection")
        self.test_btn.clicked.connect(lambda: test(self))
        self.result = QLabel()
        self.result.setWordWrap(True)
        test_row = QHBoxLayout()
        test_row.addWidget(self.test_btn)
        test_row.addWidget(self.result, 1)
        grid.addWidget(QLabel("API key"), 0, 0)
        grid.addLayout(key_row, 0, 1)
        grid.addWidget(self.key_problem, 1, 1)
        grid.addWidget(QLabel("Model"), 2, 0)
        grid.addWidget(self.model_combo, 2, 1)
        self.balance_lbl = self.balance_btn = None
        if prov.has_balance:
            self.balance_lbl = QLabel("—")
            self.balance_lbl.setTextFormat(Qt.TextFormat.RichText)
            self.balance_lbl.setOpenExternalLinks(True)
            self.balance_lbl.setWordWrap(True)
            self.balance_btn = QPushButton()
            self.balance_btn.setIcon(icons.icon("refresh-cw", "muted"))
            self.balance_btn.setToolTip("Check the balance again")
            self.balance_btn.clicked.connect(lambda: refresh_balance())
            balance_row = QHBoxLayout()
            balance_row.addWidget(self.balance_lbl, 1)
            balance_row.addWidget(self.balance_btn)
            grid.addWidget(QLabel("Balance"), 3, 0)
            grid.addLayout(balance_row, 3, 1)
        else:
            host = prov.console_url.split("//", 1)[-1]
            billing = QLabel(f"Usage and billing: <a href='{prov.console_url}' "
                             f"style='color:{COLORS['accent']}'>{host}</a>")
            billing.setTextFormat(Qt.TextFormat.RichText)
            billing.setOpenExternalLinks(True)
            billing.setObjectName("muted")
            billing.setWordWrap(True)
            grid.addWidget(QLabel("Billing"), 3, 0)
            grid.addWidget(billing, 3, 1)
        grid.addLayout(test_row, 4, 0, 1, 2)
        grid.setRowStretch(5, 1)

    def set_models(self, models: list[str], selected: str) -> None:
        names = list(dict.fromkeys([*models, *self.provider.known_models, selected]))
        self.model_combo.clear()
        self.model_combo.addItems(names)
        self.model_combo.setCurrentText(selected)

    def model(self) -> str:
        return self.model_combo.currentText().strip() or self.provider.default_model


class ApiSection(Section):
    """A fixed list of AI providers (DeepSeek, Claude, Gemini); the current one writes the
    answers and the summaries. Select a provider to see its key and model; "Set as current"
    (or double-click) chooses it. Keys go to Credential Manager on Save/Apply."""

    title = "API"
    icon = "key-round"
    reset_hint = "Restore the defaults of this page (DeepSeek current; the API keys are kept)"
    LIST_WIDTH = 150
    _tested = Signal(object)  # (provider id, ok, message, models) from the test thread
    _balance_ready = Signal(object)  # (key, Balance | None, error message | None)

    def __init__(self, llm=None) -> None:
        super().__init__()
        self._llm = llm
        self._ids = list(PROVIDERS)
        self._current = DEFAULT_LLM_PROVIDER
        self._original_keys: dict[str, str] = {}
        self._base_url = DEEPSEEK_BASE_URL
        self._balance_key: str | None = None  # the key whose balance is shown (None: not yet)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        hint = QLabel("Choose the AI that writes the suggested answers and the interview "
                      "summaries. Only transcript text is sent, and only to the current one.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        body = QHBoxLayout()
        body.setSpacing(12)
        self.provider_list = QListWidget()
        self.provider_list.setObjectName("promptList")
        self.provider_list.setFixedWidth(self.LIST_WIDTH)
        self.provider_list.setIconSize(QSize(14, 14))
        self.provider_list.currentRowChanged.connect(self._show_selected)
        self.provider_list.itemDoubleClicked.connect(self._on_double_click)
        body.addWidget(self.provider_list)

        right = QVBoxLayout()
        right.setSpacing(8)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.name_lbl = QLabel()
        self.name_lbl.setObjectName("panelTitle")
        self.name_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.current_badge = current_badge("This provider writes the answers and summaries")
        self.current_btn = QPushButton(icons.icon("check"), "Set as current")
        self.current_btn.setToolTip("Answer with this provider (double-clicking it in the "
                                    "list does the same)")
        self.current_btn.setMinimumHeight(30)
        self.current_btn.clicked.connect(self.set_selected_current)
        top.addWidget(self.name_lbl, 1)
        top.addWidget(self.current_badge)
        top.addWidget(self.current_btn)
        right.addLayout(top)
        self.desc = QLabel()
        self.desc.setObjectName("muted")
        self.desc.setWordWrap(True)
        right.addWidget(self.desc)
        self.pages: dict[str, _ProviderPage] = {}
        self.provider_pages = QStackedWidget()
        for pid in self._ids:
            page = _ProviderPage(PROVIDERS[pid], self._test, self._toggle_key_visible,
                                 self._validate, self.refresh_balance)
            self.pages[pid] = page
            self.provider_pages.addWidget(page)
        right.addWidget(self.provider_pages)
        right.addStretch(1)
        body.addLayout(right, 1)
        lay.addLayout(body)

        grid = form_grid()
        self.context_min = QSpinBox()
        self.context_min.setRange(1, 60)
        self.context_min.setSuffix(" min")
        self.context_min.setToolTip("How much of the recent transcript is sent with each "
                                    "request. More context costs more tokens.")
        self.thinking = QCheckBox("Think before answering")
        self.thinking.setToolTip(
            "The model reasons more before it answers. The reasoning is not shown, but it is "
            "billed and delays the first words. Claude and Gemini always reason a little; "
            "this raises how much.")
        thinking_hint = QLabel("Slower and costs more; off is best during a live interview.")
        thinking_hint.setObjectName("muted")
        thinking_hint.setWordWrap(True)
        thinking_box = QVBoxLayout()
        thinking_box.setSpacing(2)
        thinking_box.addWidget(self.thinking)
        thinking_box.addWidget(thinking_hint)
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 2.0)
        self.temperature.setSingleStep(0.1)
        self.temperature.setDecimals(1)
        self.temperature.setFixedWidth(180)  # same width as the other number fields
        self.temperature_hint = QLabel("Lower is more focused, higher more varied")
        self.temperature_hint.setObjectName("muted")
        self.temperature_hint.setWordWrap(True)  # never widens the page
        temperature_row = QHBoxLayout()
        temperature_row.addWidget(self.temperature)
        temperature_row.addSpacing(8)
        temperature_row.addWidget(self.temperature_hint, 1)
        self.thinking.toggled.connect(self._update_temperature_enabled)
        grid.addWidget(QLabel("Transcript sent"), 0, 0)
        grid.addWidget(self.context_min, 0, 1, Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(QLabel("Thinking"), 1, 0, Qt.AlignmentFlag.AlignTop)
        grid.addLayout(thinking_box, 1, 1)
        grid.addWidget(QLabel("Temperature"), 2, 0)
        grid.addLayout(temperature_row, 2, 1)
        lay.addLayout(grid)
        note = QLabel("Keys are stored in Windows Credential Manager, never in settings files "
                      "or logs. Answers need credit on the provider's account.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        lay.addWidget(note)
        self._tested.connect(self._show_result)
        self._balance_ready.connect(self._show_balance)

    # --- widgets of the selected provider (the page shown) ---------------------------------
    @property
    def page(self) -> _ProviderPage:
        return self.pages[self.selected_provider() or self._current]

    @property
    def key_edit(self) -> QLineEdit:
        return self.page.key_edit

    @property
    def show_key(self) -> QPushButton:
        return self.page.show_key

    @property
    def model_combo(self) -> QComboBox:
        return self.page.model_combo

    @property
    def test_btn(self) -> QPushButton:
        return self.page.test_btn

    @property
    def result(self) -> QLabel:
        return self.page.result

    @property
    def balance_lbl(self) -> QLabel:
        return self.pages[LLM_DEEPSEEK].balance_lbl

    @property
    def balance_btn(self) -> QPushButton:
        return self.pages[LLM_DEEPSEEK].balance_btn

    # --- Section API -------------------------------------------------------------------------
    def load(self, settings: Settings) -> None:
        llm = settings.llm
        self._current = llm.provider if llm.provider in self._ids else DEFAULT_LLM_PROVIDER
        self._base_url = llm.base_url
        for pid, page in self.pages.items():
            self._original_keys[pid] = secrets.get_llm_key(pid) or ""
            page.key_edit.setText(self._original_keys[pid])
            page.set_models([], llm_model(llm, pid))
            page.result.setText("")
        self.context_min.setValue(llm.context_minutes)
        self.thinking.setChecked(llm.thinking)
        self.temperature.setValue(llm.temperature)
        self._balance_key = None  # checked again when the DeepSeek page is next shown
        self._refresh(self._ids.index(self._current))

    def apply(self, settings: Settings) -> None:
        llm = settings.llm
        llm.provider = self._current
        llm.model = self.pages[LLM_DEEPSEEK].model()
        llm.claude_model = self.pages[LLM_CLAUDE].model()
        llm.gemini_model = self.pages[LLM_GEMINI].model()
        llm.context_minutes = self.context_min.value()
        llm.thinking = self.thinking.isChecked()
        llm.temperature = round(self.temperature.value(), 1)
        for pid, page in self.pages.items():
            key = page.key_edit.text().strip()
            if key != self._original_keys.get(pid, ""):
                secrets.set_llm_key(pid, key)  # empty = remove
                self._original_keys[pid] = key

    def reset_defaults(self) -> None:  # the keys are deliberately kept
        defaults = LlmSettings()
        self._current = defaults.provider
        for pid, page in self.pages.items():
            page.set_models([], llm_model(defaults, pid))
        self.context_min.setValue(defaults.context_minutes)
        self.thinking.setChecked(defaults.thinking)
        self.temperature.setValue(defaults.temperature)
        self._refresh(self._ids.index(self._current))

    # --- the provider list -------------------------------------------------------------------
    @property
    def current_provider(self) -> str:
        return self._current

    def selected_provider(self) -> str | None:
        row = self.provider_list.currentRow()
        return self._ids[row] if 0 <= row < len(self._ids) else None

    def _refresh(self, select: int) -> None:
        self.provider_list.blockSignals(True)
        self.provider_list.clear()
        for pid in self._ids:
            name = PROVIDERS[pid].label
            current = pid == self._current
            self.provider_list.addItem(choice_item(
                name, current, name + ("\nCurrent: writes the answers and summaries" if current
                                       else "\nDouble-click to make it current")))
        self.provider_list.blockSignals(False)
        self.provider_list.setCurrentRow(select)
        self._show_selected(select)
        self._validate()
        self._update_temperature_enabled()

    def _show_selected(self, row: int) -> None:
        if not 0 <= row < len(self._ids):
            return
        pid = self._ids[row]
        prov = PROVIDERS[pid]
        self.name_lbl.setText(prov.label)
        self.desc.setText(prov.description)
        self.provider_pages.setCurrentIndex(row)
        current = pid == self._current
        self.current_badge.setVisible(current)
        self.current_btn.setVisible(not current)
        if prov.has_balance and self._balance_key is None:
            self.refresh_balance()  # only once DeepSeek is looked at

    def _on_double_click(self, item: QListWidgetItem) -> None:
        self.provider_list.setCurrentItem(item)
        self.set_selected_current()

    def set_selected_current(self) -> None:
        pid = self.selected_provider()
        if pid is not None:
            self._current = pid
            self._refresh(self._ids.index(pid))

    def _validate(self) -> None:
        """The current provider needs a key."""
        bad = False
        for pid, page in self.pages.items():
            missing = pid == self._current and not page.key_edit.text().strip()
            page.key_problem.setText(
                f"Add your {PROVIDERS[pid].label} API key, or make another provider current."
                if missing else "")
            page.key_problem.setVisible(missing)
            bad = bad or missing
        self.problems_changed.emit(bad)

    def has_problems(self) -> bool:
        return any(page.key_problem.text() for page in self.pages.values())

    def _update_temperature_enabled(self) -> None:
        prov = PROVIDERS[self._current]
        if not prov.takes_temperature:
            tip = f"{prov.label} doesn't take a temperature; it is not sent."
        elif self._current == LLM_DEEPSEEK and self.thinking.isChecked():
            tip = "DeepSeek ignores temperature while thinking is on."
        else:
            tip = ""
        on = not tip
        self.temperature.setEnabled(on)
        self.temperature_hint.setEnabled(on)
        self.temperature.setToolTip(tip or "How varied the answers are (1.0 is the usual "
                                           "default).")
        self.temperature_hint.setToolTip(tip)

    @staticmethod
    def _toggle_key_visible(page: _ProviderPage, on: bool) -> None:
        page.key_edit.setEchoMode(QLineEdit.EchoMode.Normal if on
                                  else QLineEdit.EchoMode.Password)
        page.show_key.setIcon(icons.icon("eye-off" if on else "eye", "muted"))
        page.show_key.setToolTip("Hide the key" if on else "Show the key")

    # --- clients -----------------------------------------------------------------------------
    def _client_factory(self):
        return self._llm.factory if self._llm is not None else make_client

    def _endpoint(self, pid: str, key: str) -> Endpoint:
        return Endpoint(pid, key, self._base_url if pid == LLM_DEEPSEEK else "")

    # --- DeepSeek balance --------------------------------------------------------------------
    def refresh_balance(self, key: str | None = None) -> None:
        """Check DeepSeek's balance in the background: the stored key, or the one tested."""
        key = (key if key is not None else self._original_keys.get(LLM_DEEPSEEK, "")).strip()
        self._balance_key = key
        if not key:
            self._show_balance(("", None, "Add an API key to see the balance."))
            return
        self.balance_btn.setEnabled(False)
        self.balance_lbl.setStyleSheet(f"color: {COLORS['muted']}")
        self.balance_lbl.setText("checking…")
        self.balance_lbl.setToolTip("")
        factory, ep = self._client_factory(), self._endpoint(LLM_DEEPSEEK, key)

        def run() -> None:
            try:
                outcome = (key, factory(ep).balance(), None)
            except LlmError as e:
                outcome = (key, None, e.message)
            except Exception as e:  # noqa: BLE001
                outcome = (key, None, f"Balance check failed: {type(e).__name__}")
            self._emit_balance(outcome)

        threading.Thread(target=run, name="llm-balance", daemon=True).start()

    def _emit_balance(self, outcome) -> None:
        log.info("llm: balance check %s", "ok" if outcome[1] is not None else "failed")
        try:
            self._balance_ready.emit(outcome)
        except RuntimeError:  # panel closed meanwhile
            pass

    def _show_balance(self, outcome) -> None:
        key, bal, error = outcome
        if key != self._balance_key:
            return  # an older check finished after a newer one started
        self.balance_btn.setEnabled(True)
        if bal is None:
            self.balance_lbl.setStyleSheet(f"color: {COLORS['muted']}")
            self.balance_lbl.setText("—")
            self.balance_lbl.setToolTip(error or "Could not check the balance (no connection?)")
        elif bal.available:
            self.balance_lbl.setStyleSheet(f"color: {COLORS['text']}")
            self.balance_lbl.setText(escape(bal.text))
            self.balance_lbl.setToolTip("Credit left on your DeepSeek account")
        else:
            self.balance_lbl.setStyleSheet(f"color: {STATUS_COLORS[Status.ERROR]}")
            self.balance_lbl.setText(
                f"{escape(bal.text)} — empty · "
                f"<a href='{TOP_UP_URL}' style='color:{COLORS['accent']}'>Top up</a>")
            self.balance_lbl.setToolTip("Answers fail until you add credit on your DeepSeek "
                                        "account.")

    # --- Test Connection ---------------------------------------------------------------------
    def _test(self, page: _ProviderPage | None = None) -> None:
        page = page or self.page
        pid = page.provider.id
        key = page.key_edit.text().strip()
        if not key:
            self._show_result((pid, False, "Enter an API key first.", []))
            return
        page.test_btn.setEnabled(False)
        page.result.setStyleSheet(f"color: {COLORS['muted']}")
        page.result.setText("Testing…")
        factory, ep = self._client_factory(), self._endpoint(pid, key)
        if page.provider.has_balance:
            self._balance_key = key
            self.balance_btn.setEnabled(False)

        def run() -> None:
            bal = None
            try:
                client = factory(ep)
                models = client.list_models()
                bal = client.balance()
            except LlmError as e:
                outcome = (pid, False, e.message, [])
            except Exception as e:  # noqa: BLE001
                outcome = (pid, False, f"Test failed: {type(e).__name__}", [])
            else:
                msg = f"✓ Connected · {len(models)} models"
                if bal is not None:
                    msg += f" · balance {bal.text}"
                    if not bal.available:
                        msg += ". The balance is empty: answers will fail until you add credit."
                outcome = (pid, True if bal is None or bal.available else None, msg, models)
            log.info("llm: %s key test %s", pid, "ok" if outcome[1] else "failed")
            try:
                self._tested.emit(outcome)
            except RuntimeError:  # panel closed meanwhile
                return
            if page.provider.has_balance:
                self._emit_balance((key, bal, None if outcome[1] is not False else outcome[2]))

        threading.Thread(target=run, name="llm-test", daemon=True).start()

    def _show_result(self, outcome) -> None:
        pid, ok, msg, models = outcome
        page = self.pages[pid]
        page.test_btn.setEnabled(True)
        color = {True: STATUS_COLORS[Status.LISTENING], None: STATUS_COLORS[Status.PAUSED],
                 False: STATUS_COLORS[Status.ERROR]}[ok]
        page.result.setStyleSheet(f"color: {color}")
        page.result.setText(msg if ok is not False else f"✗ {msg}")
        if models:
            page.set_models(models, page.model())


class PromptSection(Section):
    """Saved prompts: what the AI is told about a job, next to the live transcript.

    The selected one is edited on the right: a job description, a résumé and a proposal, each
    with a checkbox that shows its field and sends it. One prompt is current (sent).

    Works on the panel's copy like every section: Save/Apply keep the changes, Cancel
    discards them (including new, renamed and deleted prompts).
    """

    title = "Prompts"
    icon = "message-square-text"
    expanding = True
    resettable = False
    LIST_WIDTH = 170
    TEXTS = (  # field, title, hint while empty
        ("job_description", "Job Description", "Paste the job description…"),
        ("resume", "Resume", "Upload a file, or paste your resume as text…"),
        ("proposal", "Proposal", "Paste the proposal or cover letter you sent…"),
    )

    def __init__(self) -> None:
        super().__init__()
        self._prompts: list[dict] = []
        self._current = ""
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        hint = QLabel("What the AI gets with every request, besides the live transcript. Keep "
                      "one per job and choose which one is current. Only what you check is "
                      "sent.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        body = QHBoxLayout()
        body.setSpacing(12)
        left = QVBoxLayout()
        left.setSpacing(6)
        self.list = QListWidget()
        self.list.setObjectName("promptList")
        self.list.setFixedWidth(self.LIST_WIDTH)
        self.list.setIconSize(QSize(14, 14))
        self.list.currentRowChanged.connect(self._show_selected)
        self.list.itemDoubleClicked.connect(self._on_double_click)
        left.addWidget(self.list, 1)
        tools = QHBoxLayout()
        tools.setSpacing(6)
        self.new_btn = self._tool("plus", "New prompt", self.new_prompt)
        self.duplicate_btn = self._tool("copy", "Duplicate", self.duplicate_selected)
        self.rename_btn = self._tool("pencil", "Rename (F2)", self.rename_selected)
        self.delete_btn = self._tool("trash-2", "Delete (Del)", self.delete_selected)
        for b in (self.new_btn, self.duplicate_btn, self.rename_btn, self.delete_btn):
            tools.addWidget(b)
        tools.addStretch(1)
        left.addLayout(tools)
        body.addLayout(left)

        right = QVBoxLayout()
        right.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.name_lbl = QLabel()
        self.name_lbl.setObjectName("panelTitle")
        self.name_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.current_btn = QPushButton(icons.icon("check"), "Set as current")
        self.current_btn.setToolTip("Send this prompt with every request (double-click a "
                                    "prompt in the list does the same)")
        self.current_btn.setMinimumHeight(30)
        self.current_btn.clicked.connect(self.set_selected_current)
        self.current_badge = current_badge("This prompt is sent with every request")
        top.addWidget(self.name_lbl, 1)
        top.addWidget(self.current_badge)
        top.addWidget(self.current_btn)
        right.addLayout(top)
        self.checks: dict[str, QCheckBox] = {}
        self.editors: dict[str, QPlainTextEdit] = {}
        self.upload_btn = QPushButton(icons.icon("upload"), "Upload PDF or Word")
        self.upload_btn.setToolTip("Read the text of a PDF or .docx file into this field. Only "
                                   "the text is kept, not the file.")
        self.upload_btn.setAutoDefault(False)
        self.upload_btn.clicked.connect(self.upload_resume)
        for key, title, placeholder in self.TEXTS:
            check = QCheckBox(title)
            check.setMinimumHeight(30)
            check.toggled.connect(lambda on, k=key: self._on_toggled(k, on))
            editor = QPlainTextEdit()
            # The visible fields share the free height; the page scrolls below the minimum.
            editor.setMinimumHeight(80)
            editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
            editor.setPlaceholderText(placeholder)
            editor.setAccessibleName(title)
            editor.setTabChangesFocus(True)
            editor.textChanged.connect(lambda k=key: self._on_text_changed(k))
            self.checks[key], self.editors[key] = check, editor
            row = QHBoxLayout()
            row.addWidget(check, 1)
            if key == "resume":
                row.addWidget(self.upload_btn)
            right.addLayout(row)
            right.addWidget(editor, 1)
        right.addStretch(0)  # takes the space only while every field is hidden
        self.info_lbl = QLabel()
        self.info_lbl.setObjectName("muted")
        self.info_lbl.setWordWrap(True)
        right.addWidget(self.info_lbl)
        body.addLayout(right, 1)
        lay.addLayout(body, 1)

        for key, slot in ((QKeySequence(Qt.Key.Key_F2), self.rename_selected),
                          (QKeySequence(QKeySequence.StandardKey.Delete), self.delete_selected)):
            action = QAction(self.list)
            action.setShortcut(key)
            action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
            action.triggered.connect(slot)
            self.list.addAction(action)

    def _tool(self, icon: str, tip: str, slot) -> QPushButton:
        b = QPushButton(icons.icon(icon), "")
        b.setToolTip(tip)
        b.setAccessibleName(tip)
        b.setFixedSize(36, 30)
        b.setAutoDefault(False)
        b.clicked.connect(slot)
        return b

    # --- Section API ---------------------------------------------------------------------------
    def load(self, settings: Settings) -> None:
        self._prompts = [dict(p) for p in settings.llm.prompts]
        i = find_prompt(self._prompts, settings.llm.current_prompt)
        self._current = self._prompts[max(0, i)]["name"]
        self._refresh(max(0, i))

    def apply(self, settings: Settings) -> None:
        settings.llm.prompts = [dict(p) for p in self._prompts]
        settings.llm.current_prompt = self._current
        normalize_prompts(settings.llm)

    # --- state -----------------------------------------------------------------------------------
    def names(self) -> list[str]:
        return [p["name"] for p in self._prompts]

    @property
    def current_name(self) -> str:
        return self._current

    def selected_row(self) -> int:
        row = self.list.currentRow()
        return row if 0 <= row < len(self._prompts) else -1

    def _refresh(self, select: int) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for p in self._prompts:
            is_current = p["name"] == self._current
            self.list.addItem(choice_item(
                p["name"], is_current,
                p["name"] + ("\nCurrent: sent with every request" if is_current
                             else "\nDouble-click to make it current")))
        self.list.blockSignals(False)
        self.list.setCurrentRow(min(max(0, select), len(self._prompts) - 1))
        self._show_selected(self.list.currentRow())

    def _show_selected(self, row: int) -> None:
        valid = 0 <= row < len(self._prompts)
        p = self._prompts[row] if valid else new_prompt("")
        for key in PROMPT_FIELDS:
            check, editor = self.checks[key], self.editors[key]
            for w in (check, editor):
                w.blockSignals(True)
            check.setChecked(p[f"use_{key}"])
            editor.setPlainText(p[key])
            for w in (check, editor):
                w.blockSignals(False)
            check.setEnabled(valid)
            self._show_field(key, p[f"use_{key}"])
        self.name_lbl.setText(p["name"])
        self.name_lbl.setToolTip(p["name"])
        is_current = valid and p["name"] == self._current
        self.current_badge.setVisible(is_current)
        self.current_btn.setVisible(valid and not is_current)
        for b in (self.duplicate_btn, self.rename_btn):
            b.setEnabled(valid)
        self.delete_btn.setEnabled(valid and len(self._prompts) > 1)
        self.delete_btn.setToolTip("Delete (Del)" if len(self._prompts) > 1
                                   else "The last prompt can't be deleted")
        self._update_info()

    def _show_field(self, key: str, on: bool) -> None:
        self.editors[key].setVisible(on)
        if key == "resume":
            self.upload_btn.setVisible(on)

    def _on_toggled(self, key: str, on: bool) -> None:
        row = self.selected_row()
        if row >= 0:
            self._prompts[row][f"use_{key}"] = on
        self._show_field(key, on)
        if on:
            self.editors[key].setFocus()
        self._update_info()

    def _on_text_changed(self, key: str) -> None:
        row = self.selected_row()
        if row >= 0:
            self._prompts[row][key] = self.editors[key].toPlainText()
        self._update_info()

    def _update_info(self) -> None:
        row = self.selected_row()
        if row < 0:
            self.info_lbl.setText("")
            return
        # ~4 characters per token for English
        tokens = round((len(SYSTEM_PROMPT) + len(user_message(self._prompts[row], ""))) / 4)
        self.info_lbl.setText(f"About {tokens:,} tokens with every request, plus the transcript.")

    # --- actions -----------------------------------------------------------------------------
    def _ask_name(self, title: str, initial: str, own_row: int = -1) -> str | None:
        text, ok = QInputDialog.getText(self, title, "Name:", text=initial)
        if not ok:
            return None
        name = clean_prompt_name(text)
        if not name:
            QMessageBox.warning(self, title, "Enter a name for the prompt.")
            return None
        clash = find_prompt(self._prompts, name)
        if clash >= 0 and clash != own_row:
            QMessageBox.warning(self, title, f"A prompt named “{name}” already exists.")
            return None
        return name

    def new_prompt(self) -> None:
        name = self._ask_name("New prompt", unique_prompt_name(self._prompts, "New prompt"))
        if name is None:
            return
        self._prompts.append(new_prompt(name))
        self._refresh(len(self._prompts) - 1)

    def duplicate_selected(self) -> None:
        row = self.selected_row()
        if row < 0:
            return
        p = self._prompts[row]
        copy_ = {**p, "name": unique_prompt_name(self._prompts, f"{p['name']} copy")}
        self._prompts.insert(row + 1, copy_)
        self._refresh(row + 1)

    def rename_selected(self) -> None:
        row = self.selected_row()
        if row < 0:
            return
        old = self._prompts[row]["name"]
        name = self._ask_name("Rename prompt", old, own_row=row)
        if name is None or name == old:
            return
        self._prompts[row]["name"] = name
        if self._current == old:
            self._current = name
        self._refresh(row)

    def delete_selected(self) -> None:
        row = self.selected_row()
        if row < 0 or len(self._prompts) <= 1:
            return
        name = self._prompts[row]["name"]
        is_current = name == self._current
        remaining = self._prompts[:row] + self._prompts[row + 1:]
        new_row = min(row, len(remaining) - 1)  # the prompt that takes the deleted one's place
        text = f"Delete the prompt “{name}”?"
        if is_current:
            text += (f"\n\nIt is the current prompt; “{remaining[new_row]['name']}” becomes "
                     "current.")
        text += "\n\nCancel in Settings still undoes this."
        answer = QMessageBox.question(
            self, "Delete prompt", text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._prompts = remaining
        if is_current:
            self._current = self._prompts[new_row]["name"]
        self._refresh(new_row)

    def upload_resume(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Upload resume", "", FILE_FILTER)
        if not path:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            text, problem = extract_text(path), ""
        except DocumentError as e:
            text, problem = "", str(e)
        finally:
            QApplication.restoreOverrideCursor()
        if problem:
            QMessageBox.warning(self, "Upload resume", problem)
            return
        editor = self.editors["resume"]
        if editor.toPlainText().strip() and QMessageBox.question(
                self, "Upload resume", "Replace the text in the Resume field with the text of "
                "this file?") != QMessageBox.StandardButton.Yes:
            return
        editor.setPlainText(text)

    def _on_double_click(self, item: QListWidgetItem) -> None:
        self.list.setCurrentItem(item)
        self.set_selected_current()

    def set_selected_current(self) -> None:
        row = self.selected_row()
        if row < 0:
            return
        self._current = self._prompts[row]["name"]
        self._refresh(row)


class AudioSection(Section):
    title = "Audio"
    icon = "audio-lines"

    def __init__(self, capture=None) -> None:
        super().__init__()
        self._capture = capture
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        hint = QLabel("Call audio is the speakers or headset your meeting app plays through. "
                      "Use headphones so the microphone doesn't pick up the interviewer.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        grid = form_grid()
        self.mic_combo = QComboBox()
        self.loop_combo = QComboBox()
        self.mic_meter = LevelMeter("Microphone level", "mic")
        self.loop_meter = LevelMeter("Call audio level", "volume-2")
        self.mic_state = QLabel()
        self.loop_state = QLabel()
        for lbl in (self.mic_state, self.loop_state):
            lbl.setObjectName("muted")
            lbl.setWordWrap(True)
        for row, (label, combo, meter, state) in enumerate((
            ("Microphone (You)", self.mic_combo, self.mic_meter, self.mic_state),
            ("Call audio (Interviewer)", self.loop_combo, self.loop_meter, self.loop_state),
        )):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(20)
            grid.addWidget(QLabel(label), row * 2, 0)
            grid.addWidget(combo, row * 2, 1)
            grid.addWidget(meter, row * 2, 2)
            grid.addWidget(state, row * 2 + 1, 1, 1, 2)
        lay.addLayout(grid)

        self.keepalive = QCheckBox("Keep call-audio capture active during silence (recommended)")
        self.keepalive.setToolTip("Plays inaudible silence on the call-audio device so Windows "
                                  "keeps delivering audio; lets the app detect disconnects.")
        lay.addWidget(self.keepalive)

        row = QHBoxLayout()
        note = QLabel("Meters show the devices currently in use. Changes apply on Save.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        refresh = QPushButton("Refresh devices")
        refresh.setEnabled(capture is not None)
        refresh.clicked.connect(self._refresh)
        row.addWidget(note, 1)
        row.addWidget(refresh)
        lay.addLayout(row)

        self._mic_value = ""
        self._loop_value = ""
        if capture is not None:
            capture.devices_changed.connect(self._on_devices_changed)
            capture.status_changed.connect(self._show_status)
            capture.level.connect(self._on_level)
            self._show_status()

    # Section API
    def load(self, settings: Settings) -> None:
        self._mic_value = settings.audio.mic_device
        self._loop_value = settings.audio.loopback_device
        self.keepalive.setChecked(settings.audio.keepalive)
        self._repopulate()

    def apply(self, settings: Settings) -> None:
        settings.audio.mic_device = self.mic_combo.currentData() or ""
        settings.audio.loopback_device = self.loop_combo.currentData() or ""
        settings.audio.keepalive = self.keepalive.isChecked()

    def reset_defaults(self) -> None:
        self._mic_value = self._loop_value = ""
        self.keepalive.setChecked(True)
        self._repopulate()

    # internals
    def _refresh(self) -> None:
        self._capture.refresh()

    def _on_devices_changed(self) -> None:
        self._remember_selection()  # keep an unsaved choice across reconnects
        self._repopulate()

    def _remember_selection(self) -> None:
        if self.mic_combo.count():
            self._mic_value = self.mic_combo.currentData() or ""
        if self.loop_combo.count():
            self._loop_value = self.loop_combo.currentData() or ""

    def _repopulate(self) -> None:
        devs = self._capture.devices() if self._capture is not None else None
        _fill(self.mic_combo, devs.mics if devs else (), devs.default_mic if devs else None,
              self._mic_value)
        _fill(self.loop_combo, devs.renders if devs else (),
              devs.default_render if devs else None, self._loop_value)

    def _show_status(self) -> None:
        st = self._capture.status()
        for src, label, meter in (("mic", self.mic_state, self.mic_meter),
                                  ("loopback", self.loop_state, self.loop_meter)):
            s = st[src]
            text = f"In use: {s.device} — {s.state.value}" if s.device else s.state.value
            if s.fell_back:
                text += " (saved device not found; using Windows default)"
            if s.error and s.state is not SourceState.RUNNING:
                text += f" — {s.error}"
            label.setText(text)
            meter.set_active(s.state is SourceState.RUNNING)

    def _on_level(self, source: str, db: float) -> None:
        (self.mic_meter if source == "mic" else self.loop_meter).set_level_db(db)


def _fill(combo: QComboBox, names, default: str | None, selected: str) -> None:
    combo.blockSignals(True)
    combo.clear()
    combo.addItem(f"Windows default ({default})" if default else "Windows default", "")
    for name in names:
        combo.addItem(name, name)
    if selected and selected not in names:
        combo.addItem(f"{selected} (not connected)", selected)
    combo.setCurrentIndex(max(0, combo.findData(selected)))
    combo.blockSignals(False)


class HotkeysSection(Section):
    title = "Hotkeys"
    icon = "keyboard"

    def __init__(self, hotkeys=None) -> None:
        super().__init__()
        self._manager = hotkeys
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("Work from any app, even while this window is hidden. Click a box and "
                      "press the new combination; use the × button to turn a hotkey off.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        grid = form_grid()
        self.edits: dict[str, QKeySequenceEdit] = {}
        self.problems: dict[str, QLabel] = {}
        for row, (action, label) in enumerate(HOTKEY_LABELS.items()):
            edit = QKeySequenceEdit()
            edit.setMaximumSequenceLength(1)
            edit.setClearButtonEnabled(True)
            clear = edit.findChild(QAction, "_q_qlineeditclearaction")
            if clear is not None:
                clear.setIcon(icons.icon("x", "muted"))
            edit.keySequenceChanged.connect(self._validate)
            problem = QLabel()
            problem.setStyleSheet(f"color: {STATUS_COLORS[Status.ERROR]}")
            problem.setWordWrap(True)
            problem.hide()
            grid.addWidget(QLabel(label), row * 2, 0)
            grid.addWidget(edit, row * 2, 1)
            grid.addWidget(problem, row * 2 + 1, 1)
            self.edits[action] = edit
            self.problems[action] = problem
        lay.addLayout(grid)

    def load(self, settings: Settings) -> None:
        for action, edit in self.edits.items():
            edit.blockSignals(True)
            edit.setKeySequence(QKeySequence.fromString(
                settings.hotkeys.get(action, ""), QKeySequence.SequenceFormat.PortableText))
            edit.blockSignals(False)
        self._validate()

    def apply(self, settings: Settings) -> None:
        for action, text in self.values().items():
            settings.hotkeys[action] = text

    def reset_defaults(self) -> None:
        self.load(Settings())

    def values(self) -> dict[str, str]:
        return {a: e.keySequence().toString(QKeySequence.SequenceFormat.PortableText)
                for a, e in self.edits.items()}

    def _validate(self) -> None:
        values = self.values()
        owners: dict[str, str] = {}
        for action, text in values.items():
            problem = ""
            if text:
                try:
                    hk.parse(text)
                except hk.HotkeyError as e:
                    problem = str(e)
                if not problem and text in owners:
                    problem = f"same as “{HOTKEY_LABELS[owners[text]]}”"
                if not problem and self._manager is not None:
                    problem = self._manager.is_available(text, own_action=action)
                owners.setdefault(text, action)
            label = self.problems[action]
            label.setText(problem)
            label.setVisible(bool(problem))
        self.problems_changed.emit(self.has_problems())

    def has_problems(self) -> bool:
        return any(lbl.text() for lbl in self.problems.values())


MODEL_LABELS = {
    "small.en": "small.en — most accurate (≈2 s per sentence)",
    "base.en": "base.en — fastest (≈0.6 s per sentence)",
}


class TranscriptionSection(Section):
    """A fixed list of speech-to-text engines (Local, Deepgram); one is current.

    Like Prompts, but the list never changes: select an engine to see its settings, and
    "Set as current" (or double-click) chooses the one that transcribes. Changes apply on
    Save/Apply like every page; the Deepgram key goes to Credential Manager then.
    """

    title = "Transcription"
    icon = "captions"
    reset_hint = "Restore the defaults of this page (the Local engine; the Deepgram key is kept)"
    LIST_WIDTH = 170
    ENGINES = {
        ASR_ENGINE_LOCAL: (
            "Local (this PC)",
            "Faster-Whisper runs on this PC: audio never leaves it, and it works offline. It "
            "uses the CPU; the model downloads once, on first use."),
        ASR_ENGINE_DEEPGRAM: (
            "Deepgram (cloud)",
            "Deepgram transcribes in the cloud: usually faster and more accurate than the "
            "local model, and light on the CPU. Needs an internet connection and a Deepgram "
            "API key."),
    }
    _tested = Signal(object)  # (ok, message) from the test thread
    _balance_ready = Signal(object)  # (key, DeepgramBalance | None, error message | None)

    def __init__(self, transcription=None, deepgram_factory=None) -> None:
        super().__init__()
        self._service = transcription
        self._factory = deepgram_factory or (
            transcription.deepgram_factory() if transcription is not None else DeepgramClient)
        self._engines = list(ASR_ENGINES)
        self._current = DEFAULT_ASR_ENGINE
        self._original_key = ""
        self._balance_key: str | None = None  # the key whose balance is shown (None: not yet)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        hint = QLabel("Choose how speech becomes text. The current engine transcribes both "
                      "your microphone and the call audio.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        body = QHBoxLayout()
        body.setSpacing(12)
        self.engine_list = QListWidget()
        self.engine_list.setObjectName("promptList")
        self.engine_list.setFixedWidth(self.LIST_WIDTH)
        self.engine_list.setIconSize(QSize(14, 14))
        self.engine_list.currentRowChanged.connect(self._show_selected)
        self.engine_list.itemDoubleClicked.connect(self._on_double_click)
        body.addWidget(self.engine_list)

        right = QVBoxLayout()
        right.setSpacing(8)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.name_lbl = QLabel()
        self.name_lbl.setObjectName("panelTitle")
        self.name_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.current_badge = current_badge("This engine transcribes the audio")
        self.current_btn = QPushButton(icons.icon("check"), "Set as current")
        self.current_btn.setToolTip("Transcribe with this engine (double-clicking it in the "
                                    "list does the same)")
        self.current_btn.setMinimumHeight(30)
        self.current_btn.clicked.connect(self.set_selected_current)
        top.addWidget(self.name_lbl, 1)
        top.addWidget(self.current_badge)
        top.addWidget(self.current_btn)
        right.addLayout(top)
        self.desc = QLabel()
        self.desc.setObjectName("muted")
        self.desc.setWordWrap(True)
        right.addWidget(self.desc)
        self.engine_pages = QStackedWidget()
        self.engine_pages.addWidget(self._local_page())
        self.engine_pages.addWidget(self._deepgram_page())
        right.addWidget(self.engine_pages)
        right.addStretch(1)
        body.addLayout(right, 1)
        lay.addLayout(body)

        grid = form_grid()
        self.pause_ms = QSpinBox()
        self.pause_ms.setRange(300, 1500)
        self.pause_ms.setSingleStep(50)
        self.pause_ms.setSuffix(" ms")
        self.pause_ms.setToolTip("How long a speaker must pause before the line is "
                                 "transcribed. Shorter = faster lines, but sentences may split.")
        grid.addWidget(QLabel("End-of-sentence pause"), 0, 0)
        grid.addWidget(self.pause_ms, 0, 1, Qt.AlignmentFlag.AlignLeft)
        self.ask_save = QCheckBox("Ask to save the transcript (with an AI summary) when "
                                  "closing or clearing it")
        self.ask_save.setToolTip("Saved as a Markdown file in a folder you choose. Off: the "
                                 "transcript is never written to disk.")
        grid.addWidget(self.ask_save, 1, 0, 1, 2)
        lay.addLayout(grid)

        self.state = QLabel()
        self.state.setObjectName("muted")
        self.state.setWordWrap(True)
        lay.addWidget(self.state)
        self._tested.connect(self._show_test_result)
        self._balance_ready.connect(self._show_balance)
        if transcription is not None:
            transcription.status_changed.connect(self._show_status)
            self._show_status()

    @staticmethod
    def _engine_grid() -> QGridLayout:
        grid = QGridLayout()
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setColumnStretch(1, 1)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        return grid

    def _local_page(self) -> QWidget:
        page = QWidget()
        grid = self._engine_grid()
        page.setLayout(grid)
        self.model_combo = QComboBox()
        self.model_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model_combo.setMinimumContentsLength(14)  # long labels never widen the page
        self.model_combo.setSizePolicy(QSizePolicy.Policy.Expanding,
                                       QSizePolicy.Policy.Fixed)
        for name in ASR_MODELS:
            self.model_combo.addItem(MODEL_LABELS.get(name, name), name)
            self.model_combo.setItemData(self.model_combo.count() - 1,
                                         MODEL_LABELS.get(name, name),
                                         Qt.ItemDataRole.ToolTipRole)
        self.threads = QSpinBox()
        self.threads.setRange(1, max(1, min(16, os.cpu_count() or 4)))
        self.threads.setToolTip("CPU threads for speech recognition. 4 is plenty; more barely "
                                "helps.")
        grid.addWidget(QLabel("Model"), 0, 0)
        grid.addWidget(self.model_combo, 0, 1)
        grid.addWidget(QLabel("CPU threads"), 1, 0)
        grid.addWidget(self.threads, 1, 1)
        grid.setRowStretch(2, 1)  # rows stay at the top when the Deepgram page is taller
        return page

    def _deepgram_page(self) -> QWidget:
        page = QWidget()
        grid = self._engine_grid()
        page.setLayout(grid)
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("Deepgram API key")
        self.key_edit.textChanged.connect(self._validate)
        self.show_key = QPushButton()
        self.show_key.setCheckable(True)
        self.show_key.setObjectName("iconToggle")
        self.show_key.setIcon(icons.icon("eye", "muted"))
        self.show_key.setToolTip("Show the key")
        self.show_key.toggled.connect(self._toggle_key_visible)
        key_row = QHBoxLayout()
        key_row.addWidget(self.key_edit, 1)
        key_row.addWidget(self.show_key)
        self.dg_model = QComboBox()
        for name in DEEPGRAM_MODELS:
            label = f"{name} (recommended)" if name == DEFAULT_DEEPGRAM_MODEL else name
            self.dg_model.addItem(label, name)
        self.test_btn = QPushButton("Test Connection")
        self.test_btn.clicked.connect(self._test)
        self.test_result = QLabel()
        self.test_result.setWordWrap(True)
        test_row = QHBoxLayout()
        test_row.addWidget(self.test_btn)
        test_row.addWidget(self.test_result, 1)
        self.dg_balance_lbl = QLabel("—")
        self.dg_balance_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.dg_balance_lbl.setOpenExternalLinks(True)
        self.dg_balance_lbl.setWordWrap(True)
        self.dg_balance_btn = QPushButton()
        self.dg_balance_btn.setIcon(icons.icon("refresh-cw", "muted"))
        self.dg_balance_btn.setToolTip("Check the balance again")
        self.dg_balance_btn.clicked.connect(lambda: self.refresh_balance())
        balance_row = QHBoxLayout()
        balance_row.addWidget(self.dg_balance_lbl, 1)
        balance_row.addWidget(self.dg_balance_btn)
        self.key_problem = QLabel()
        self.key_problem.setStyleSheet(f"color: {STATUS_COLORS[Status.ERROR]}")
        self.key_problem.setWordWrap(True)
        self.key_problem.hide()
        self.privacy_note = note = QLabel(
            "While Deepgram is current, the audio of each sentence (yours and the call's) is "
            "sent to Deepgram over HTTPS to be transcribed; nothing is saved on this PC. "
            "Deepgram bills per second of audio sent. The key is stored in Windows Credential "
            "Manager.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        grid.addWidget(QLabel("API key"), 0, 0)
        grid.addLayout(key_row, 0, 1)
        grid.addWidget(self.key_problem, 1, 1)
        grid.addWidget(QLabel("Model"), 2, 0)
        grid.addWidget(self.dg_model, 2, 1)
        grid.addWidget(QLabel("Balance"), 3, 0)
        grid.addLayout(balance_row, 3, 1)
        grid.addLayout(test_row, 4, 0, 1, 2)
        grid.addWidget(note, 5, 0, 1, 2)
        grid.setRowStretch(6, 1)
        return page

    # --- Section API ---------------------------------------------------------------------------
    def load(self, settings: Settings) -> None:
        a = settings.asr
        self._current = a.engine if a.engine in self._engines else DEFAULT_ASR_ENGINE
        self.model_combo.setCurrentIndex(max(0, self.model_combo.findData(a.model)))
        self.threads.setValue(a.cpu_threads)
        self.dg_model.setCurrentIndex(max(0, self.dg_model.findData(a.deepgram_model)))
        self._original_key = secrets.get_deepgram_key() or ""
        self.key_edit.setText(self._original_key)
        self.pause_ms.setValue(a.endpoint_silence_ms)
        self.ask_save.setChecked(settings.saving.ask_on_close)
        self._balance_key = None  # checked again when the Deepgram page is next shown
        self._refresh(self._engines.index(self._current))

    def apply(self, settings: Settings) -> None:
        a = settings.asr
        a.engine = self._current
        a.model = self.model_combo.currentData() or DEFAULT_ASR_MODEL
        a.cpu_threads = self.threads.value()
        a.deepgram_model = self.dg_model.currentData() or DEFAULT_DEEPGRAM_MODEL
        a.endpoint_silence_ms = self.pause_ms.value()
        settings.saving.ask_on_close = self.ask_save.isChecked()
        key = self.key_edit.text().strip()
        if key != self._original_key:
            secrets.set_deepgram_key(key)  # empty = remove
            self._original_key = key

    def reset_defaults(self) -> None:  # the Deepgram key is deliberately kept
        key = self.key_edit.text()
        self.load(Settings())
        self.key_edit.setText(key)

    # --- the engine list ---------------------------------------------------------------------
    @property
    def current_engine(self) -> str:
        return self._current

    def selected_engine(self) -> str | None:
        row = self.engine_list.currentRow()
        return self._engines[row] if 0 <= row < len(self._engines) else None

    def _refresh(self, select: int) -> None:
        self.engine_list.blockSignals(True)
        self.engine_list.clear()
        for engine in self._engines:
            name = self.ENGINES[engine][0]
            current = engine == self._current
            self.engine_list.addItem(choice_item(
                name, current, name + ("\nCurrent: transcribes the audio" if current
                                       else "\nDouble-click to make it current")))
        self.engine_list.blockSignals(False)
        self.engine_list.setCurrentRow(select)
        self._show_selected(select)
        self._validate()

    def _show_selected(self, row: int) -> None:
        if not 0 <= row < len(self._engines):
            return
        engine = self._engines[row]
        name, desc = self.ENGINES[engine]
        self.name_lbl.setText(name)
        self.desc.setText(desc)
        self.engine_pages.setCurrentIndex(row)
        current = engine == self._current
        self.current_badge.setVisible(current)
        self.current_btn.setVisible(not current)
        if engine == ASR_ENGINE_DEEPGRAM and self._balance_key is None:
            self.refresh_balance()  # only once Deepgram is looked at: no call for Local users

    def _on_double_click(self, item: QListWidgetItem) -> None:
        self.engine_list.setCurrentItem(item)
        self.set_selected_current()

    def set_selected_current(self) -> None:
        engine = self.selected_engine()
        if engine is not None:
            self._current = engine
            self._refresh(self._engines.index(engine))

    def _validate(self) -> None:
        """Deepgram as the current engine needs a key."""
        missing = self._current == ASR_ENGINE_DEEPGRAM and not self.key_edit.text().strip()
        self.key_problem.setText("Add your Deepgram API key, or make Local current."
                                 if missing else "")
        self.key_problem.setVisible(missing)
        self.problems_changed.emit(missing)

    def has_problems(self) -> bool:
        return bool(self.key_problem.text())

    # --- Deepgram key ------------------------------------------------------------------------
    def _toggle_key_visible(self, on: bool) -> None:
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Normal if on
                                  else QLineEdit.EchoMode.Password)
        self.show_key.setIcon(icons.icon("eye-off" if on else "eye", "muted"))
        self.show_key.setToolTip("Hide the key" if on else "Show the key")

    def _test(self) -> None:
        key = self.key_edit.text().strip()
        if not key:
            self._show_test_result((False, "Enter a Deepgram API key first."))
            return
        self.test_btn.setEnabled(False)
        self.test_result.setStyleSheet(f"color: {COLORS['muted']}")
        self.test_result.setText("Testing…")
        factory, model = self._factory, self.dg_model.currentData() or DEFAULT_DEEPGRAM_MODEL

        self._balance_key = key
        self._show_balance_checking()

        def run() -> None:
            client = None
            balance = None
            try:
                client = factory(key, model)
                client.check()
                outcome = (True, "✓ Connected: the key is accepted")
                balance = self._read_balance(client, key)
            except DeepgramError as e:
                outcome = (False, e.message)
                balance = (key, None, e.message)
            except Exception as e:  # noqa: BLE001
                outcome = (False, f"Test failed: {type(e).__name__}")
                balance = (key, None, outcome[1])
            finally:
                if client is not None:
                    client.close()
            log.info("deepgram: key test %s", "ok" if outcome[0] else "failed")
            try:
                self._tested.emit(outcome)
                self._balance_ready.emit(balance)
            except RuntimeError:  # panel closed meanwhile
                pass

        threading.Thread(target=run, name="deepgram-test", daemon=True).start()

    # --- Deepgram balance ----------------------------------------------------------------------
    @staticmethod
    def _read_balance(client, key: str):
        try:
            outcome = (key, client.balance(), None)
        except DeepgramError as e:
            outcome = (key, None, e.message)
        except Exception as e:  # noqa: BLE001
            outcome = (key, None, f"Balance check failed: {type(e).__name__}")
        log.info("deepgram: balance check %s", "ok" if outcome[1] is not None else "failed")
        return outcome

    def refresh_balance(self) -> None:
        """Check the stored key's balance in the background (Test Connection checks the typed
        key's)."""
        key = self._original_key.strip()
        self._balance_key = key
        if not key:
            self._show_balance(("", None, "Add a Deepgram API key to see the balance."))
            return
        self._show_balance_checking()
        factory, model = self._factory, self.dg_model.currentData() or DEFAULT_DEEPGRAM_MODEL

        def run() -> None:
            client = None
            try:
                client = factory(key, model)
                outcome = self._read_balance(client, key)
            except Exception as e:  # noqa: BLE001
                outcome = (key, None, f"Balance check failed: {type(e).__name__}")
            finally:
                if client is not None:
                    client.close()
            try:
                self._balance_ready.emit(outcome)
            except RuntimeError:  # panel closed meanwhile
                pass

        threading.Thread(target=run, name="deepgram-balance", daemon=True).start()

    def _show_balance_checking(self) -> None:
        self.dg_balance_btn.setEnabled(False)
        self.dg_balance_lbl.setStyleSheet(f"color: {COLORS['muted']}")
        self.dg_balance_lbl.setText("checking…")
        self.dg_balance_lbl.setToolTip("")

    def _show_balance(self, outcome) -> None:
        key, bal, error = outcome
        if key != self._balance_key:
            return  # an older check finished after a newer one started
        self.dg_balance_btn.setEnabled(True)
        lbl = self.dg_balance_lbl
        if bal is None:
            lbl.setStyleSheet(f"color: {COLORS['muted']}")
            lbl.setText(escape(error or "Could not check the balance (no connection?)"))
            lbl.setToolTip("")
            return
        where = f" “{bal.project}”" if bal.project else ""
        if bal.count == 0:
            lbl.setStyleSheet(f"color: {COLORS['muted']}")
            lbl.setText("No prepaid balance on this project")
            lbl.setToolTip(f"Deepgram project{where} has no balance; billing may be by invoice.")
        elif bal.empty:
            lbl.setStyleSheet(f"color: {STATUS_COLORS[Status.ERROR]}")
            lbl.setText(f"{escape(bal.text)}, empty · "
                        f"<a href='{DEEPGRAM_CONSOLE_URL}' style='color:{COLORS['accent']}'>"
                        "Add credit</a>")
            lbl.setToolTip("Deepgram transcription fails until you add credit.")
        else:
            text = escape(bal.text)
            model = self.dg_model.currentData() or DEFAULT_DEEPGRAM_MODEL
            if bal.is_usd:
                hours = bal.amount / deepgram_price_for(model)[0] / 60
                text += (f" <span style='color:{COLORS['muted']}'>(about "
                         f"{hours:,.0f} h of audio)</span>" if hours >= 10 else
                         f" <span style='color:{COLORS['muted']}'>(about {hours:.1f} h of "
                         "audio)</span>")
            lbl.setStyleSheet(f"color: {COLORS['text']}")
            lbl.setText(text)
            lbl.setToolTip(f"Credit left in the Deepgram project{where}, at its pay-as-you-go "
                           "price per minute")

    def _show_test_result(self, outcome) -> None:
        ok, msg = outcome
        self.test_btn.setEnabled(True)
        color = STATUS_COLORS[Status.LISTENING] if ok else STATUS_COLORS[Status.ERROR]
        self.test_result.setStyleSheet(f"color: {color}")
        self.test_result.setText(msg if ok else f"✗ {msg}")

    # --- status of the engine in use ------------------------------------------------------
    def _show_status(self) -> None:
        m = self._service.status().model
        text = f"In use now: {m.name or '—'}, {m.state.value}"
        if m.progress is not None:
            text += f" {m.progress:.0%}"
        if m.error:
            text += f" ({m.error})"
        if not m.remote:
            text += ". Local models download once and stay on this PC"
        self.state.setText(text + ".")


class UsageSection(Section):
    """Read-only: estimated cost per day for the last 30 days, one service at a time.

    The list on the left picks the service (an AI provider, or Deepgram transcription); the
    right side shows its totals and its chart. The line above the list adds them all up.
    """

    title = "Usage"
    icon = "chart-column"
    resettable = False
    DAYS = 30
    LIST_WIDTH = 150
    NOTES = {
        DEEPSEEK: "Estimated from DeepSeek's list prices, with the off-peak discount (Chinese "
                  "holidays are not detected). Answers stopped before the end report no "
                  "usage, so they aren't counted. Your exact bill is on platform.deepseek.com.",
        CLAUDE: "Estimated from Anthropic's list prices per model, including prompt-cache "
                "writes and reads. Answers stopped before the end report no usage, so they "
                "aren't counted. Your exact bill is on platform.claude.com.",
        GEMINI: "Estimated from Google's paid-tier prices; on the free tier these requests "
                "cost nothing, so this can overstate. Answers stopped before the end aren't "
                "counted. Your exact bill is in Google AI Studio.",
        DEEPGRAM: "Estimated from Deepgram's pay-as-you-go price per minute of audio sent "
                  "({price}/min for nova-3, also used for nova-2), billed per second. Your "
                  "exact bill is on console.deepgram.com.",
    }

    def __init__(self, usage: UsageLog | None = None) -> None:
        super().__init__()
        self._usage = usage
        self._totals: tuple = ()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.overall_lbl = QLabel()
        self.overall_lbl.setWordWrap(True)
        lay.addWidget(self.overall_lbl)

        body = QHBoxLayout()
        body.setSpacing(12)
        self.service_list = QListWidget()
        self.service_list.setObjectName("promptList")
        self.service_list.setFixedWidth(self.LIST_WIDTH)
        self.service_list.setIconSize(QSize(12, 12))
        for _id, name, color, _hover, _what in SERIES:
            swatch = QPixmap(12, 12)  # the series color, as on its chart
            swatch.fill(QColor(color))
            icon = QIcon(swatch)
            icon.addPixmap(swatch, QIcon.Mode.Selected)  # not tinted on the selected row
            item = QListWidgetItem(icon, name)
            item.setSizeHint(QSize(0, 28))
            self.service_list.addItem(item)
        self.service_list.currentRowChanged.connect(self._show_service)
        body.addWidget(self.service_list)

        right = QVBoxLayout()
        right.setSpacing(8)
        top = QHBoxLayout()
        self.name_lbl = QLabel()
        self.name_lbl.setObjectName("panelTitle")
        self.today_lbl = QLabel()
        self.today_lbl.setObjectName("muted")
        top.addWidget(self.name_lbl, 1)
        top.addWidget(self.today_lbl)
        right.addLayout(top)
        self.totals_lbl = QLabel()
        self.totals_lbl.setWordWrap(True)
        right.addWidget(self.totals_lbl)
        caption = QLabel(f"Estimated cost per day, last {self.DAYS} days (USD)")
        caption.setObjectName("muted")
        right.addWidget(caption)
        self.chart = UsageChart()
        right.addWidget(self.chart, 1)
        self.note = QLabel()
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        right.addWidget(self.note)
        body.addLayout(right, 1)
        lay.addLayout(body, 1)
        self.service_list.setCurrentRow(0)

    def load(self, settings: Settings) -> None:
        self.refresh()

    @property
    def service(self) -> str:
        return SERIES[max(0, self.service_list.currentRow())][0]

    def refresh(self, today=None) -> None:
        usage = self._usage or UsageLog(paths.usage_file())
        self.chart.set_days(usage.last_days(self.DAYS, today))
        total, today_usage = usage.totals(self.DAYS, today)
        first = usage.first_day()
        self._totals = (total, today_usage, f"{first.day} {first:%b %Y}" if first else "today")
        self.overall_lbl.setText(
            f"<b>{format_usd(total.total_cost)}</b> in the last {self.DAYS} days for all "
            f"services · today {format_usd(today_usage.total_cost)}")
        for row, (series, *_rest) in enumerate(SERIES):
            self.service_list.item(row).setToolTip(
                f"{format_usd(series_cost(total, series))} in the last {self.DAYS} days")
        self._show_service(self.service_list.currentRow())

    def _show_service(self, row: int) -> None:
        if not 0 <= row < len(SERIES) or not self._totals:
            return
        total, today_usage, since = self._totals
        series, name, _color, _hover, what = SERIES[row]
        self.chart.set_series(series)
        self.name_lbl.setText(f"{name} {what}")
        self.today_lbl.setText(f"Today {format_usd(series_cost(today_usage, series))}")
        self.totals_lbl.setText(
            f"<b>{format_usd(series_cost(total, series))}</b> in the last {self.DAYS} days · "
            f"{series_details(total, series)}")
        note = self.NOTES[series].format(price=format_usd(DEEPGRAM_PRICES["nova-3"]))
        self.note.setText(f"{note} Counted on this PC since {since}.")

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.refresh()  # new requests may have finished since the panel opened
        super().showEvent(event)


class _InterviewRow(QTreeWidgetItem):
    """Sorts Date by the real time and Length by minutes, not by their text."""

    def __lt__(self, other: QTreeWidgetItem) -> bool:
        col = self.treeWidget().sortColumn() if self.treeWidget() else 0
        if col in (1, 2):
            role = Qt.ItemDataRole.UserRole
            return self.data(col, role) < other.data(col, role)
        return self.text(col).lower() < other.text(col).lower()


class InterviewsSection(Section):
    """Saved interviews: open (read-only view), rename, delete. Acts immediately."""

    title = "Interviews"
    icon = "file-text"
    resettable = False
    expanding = True

    def __init__(self, library: InterviewLibrary | None = None) -> None:
        super().__init__()
        self._library = library
        self._font_size = 10
        self._save_key = ""
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        body = QHBoxLayout()
        body.setSpacing(10)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Name", "Date", "Length"])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(False)
        self.tree.setSortingEnabled(True)
        header = self.tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(False)
        self.tree.itemSelectionChanged.connect(self._update_buttons)
        self.tree.itemActivated.connect(lambda *_: self.open_selected())  # double-click/Enter
        body.addWidget(self.tree, 1)

        side = QVBoxLayout()
        side.setSpacing(8)
        self.open_btn = QPushButton(icons.icon("eye"), "Open")
        self.rename_btn = QPushButton(icons.icon("pencil"), "Rename")
        self.delete_btn = QPushButton(icons.icon("trash-2"), "Delete")
        self.folder_btn = QPushButton(icons.icon("folder-open"), "Show in folder")
        self.open_btn.clicked.connect(self.open_selected)
        self.rename_btn.clicked.connect(self.rename_selected)
        self.delete_btn.clicked.connect(self.delete_selected)
        self.folder_btn.clicked.connect(
            lambda: self.selected() and show_in_folder(self.selected().file))
        for b in (self.open_btn, self.rename_btn, self.delete_btn, self.folder_btn):
            b.setMinimumSize(140, 34)
            b.setStyleSheet("text-align: left; padding-left: 10px;")
            side.addWidget(b)
        side.addStretch(1)
        body.addLayout(side)
        lay.addLayout(body, 1)

        self.empty_lbl = QLabel()
        self.empty_lbl.setObjectName("muted")
        self.empty_lbl.setWordWrap(True)
        lay.addWidget(self.empty_lbl)
        hint = QLabel("Changes here apply immediately (Save and Cancel don't affect them). "
                      "Delete removes the file permanently.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        rename = QAction(self.tree)
        rename.setShortcut(QKeySequence(Qt.Key.Key_F2))
        rename.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        rename.triggered.connect(self.rename_selected)
        self.tree.addAction(rename)
        delete = QAction(self.tree)
        delete.setShortcut(QKeySequence(QKeySequence.StandardKey.Delete))
        delete.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        delete.triggered.connect(self.delete_selected)
        self.tree.addAction(delete)

    @property
    def library(self) -> InterviewLibrary:
        if self._library is None:
            self._library = InterviewLibrary(paths.library_file())
        return self._library

    def load(self, settings: Settings) -> None:
        self._font_size = settings.display.font_size
        self._save_key = hk.describe(settings.hotkeys.get("save_interview", ""))
        self.refresh()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.refresh()  # files may have been saved, moved or deleted meanwhile
        super().showEvent(event)

    def refresh(self, select: str | None = None) -> None:
        current = select or (self.selected().path if self.selected() else None)
        self.tree.setSortingEnabled(False)
        self.tree.clear()
        muted = QColor(COLORS["muted"])
        for e in self.library.entries():
            started = e.started_at
            name = e.name if e.exists else f"{e.name} (missing)"
            item = _InterviewRow([name, f"{started.day} {started:%b %Y, %H:%M}",
                                  f"{e.minutes} min"])
            item.setData(0, Qt.ItemDataRole.UserRole, e.path)
            item.setData(1, Qt.ItemDataRole.UserRole, e.started)  # ISO: sorts by time
            item.setData(2, Qt.ItemDataRole.UserRole, e.minutes)
            tip = e.path if e.exists else f"{e.path}\nThe file was moved or deleted."
            for col in range(3):
                item.setToolTip(col, tip)
                if not e.exists:
                    item.setForeground(col, muted)
            self.tree.addTopLevelItem(item)
            if current and e.path == current:
                self.tree.setCurrentItem(item)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(1, Qt.SortOrder.DescendingOrder)
        empty = self.tree.topLevelItemCount() == 0
        key = f" ({self._save_key})" if self._save_key else ""
        self.empty_lbl.setText(f"No saved interviews yet. Use Save{key} or save when "
                               "closing." if empty else "")
        self.empty_lbl.setVisible(empty)
        self._update_buttons()

    def selected(self) -> Entry | None:
        item = self.tree.currentItem()
        if item is None or not item.isSelected():
            return None
        return self.library.get(item.data(0, Qt.ItemDataRole.UserRole))

    def _update_buttons(self) -> None:
        e = self.selected()
        exists = e is not None and e.exists
        self.open_btn.setEnabled(exists)
        self.rename_btn.setEnabled(exists)
        self.folder_btn.setEnabled(e is not None)
        self.delete_btn.setEnabled(e is not None)
        self.delete_btn.setText("Delete" if e is None or exists else "Remove from list")

    # --- actions -----------------------------------------------------------------------------
    def open_selected(self) -> None:
        e = self.selected()
        if e is None or not e.exists:
            return
        InterviewViewer(e.file, self._font_size, self).exec()

    def rename_selected(self) -> None:
        e = self.selected()
        if e is None or not e.exists:
            return
        name, ok = QInputDialog.getText(self, "Rename interview", "Name:", text=e.name)
        if not ok or name.strip() == e.name:
            return
        try:
            new = self.library.rename(e.file, name)
        except LibraryError as err:
            QMessageBox.warning(self, "Rename interview", str(err))
            return
        self.refresh(select=str(new))

    def delete_selected(self) -> None:
        e = self.selected()
        if e is None:
            return
        if not e.exists:
            self.library.forget(e.file)
            self.refresh()
            return
        answer = QMessageBox.question(
            self, "Delete interview",
            f"Delete “{e.name}” permanently?\n\nThis can't be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.library.delete(e.file)
        except LibraryError as err:
            QMessageBox.warning(self, "Delete interview", str(err))
        self.refresh()


class AboutSection(Section):
    title = "About"
    icon = "info"

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel(f"{APP_DISPLAY_NAME} {__version__}"))
        note = QLabel("Audio is never saved. With the Local engine it is transcribed on this "
                      "PC; with Deepgram, each sentence's audio is sent to Deepgram to be "
                      "transcribed. Only transcript text is sent to the AI provider you chose "
                      "(Settings → API), and only when you ask for an answer or a summary.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        lay.addWidget(note)
        row = QHBoxLayout()
        for label, folder in (("Open log folder", paths.logs_dir()),
                              ("Open model folder", paths.models_dir())):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, f=folder: self._open(f))
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)

    @staticmethod
    def _open(folder) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


class DisplaySection(Section):
    title = "Display"
    icon = "monitor"

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        grid = form_grid()

        self.font_size = QSpinBox()
        self.font_size.setRange(8, 20)
        self.font_size.setSuffix(" pt")
        self.font_size.setToolTip("Text size of the transcript and the suggested answer. "
                                  "Other text uses the standard Windows size.")
        self.on_top = QCheckBox("Keep the full window on top of other apps")
        self.timestamps = QCheckBox("Show the time at the start of each transcript turn")
        self.action_buttons = QCheckBox(
            "Show the action buttons (Suggest, Regenerate, Copy, Clear, Pause, Save)")
        self.action_buttons.setToolTip("When hidden, use the hotkeys. Settings stays in the "
                                       "window's header.")
        self.compact = QCheckBox("Compact window")
        self.compact.setToolTip("Small window, always on top: the answer plus the last few "
                                "transcript lines. Also switched by the button in the "
                                "window header.")
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(30, 100)
        self.opacity.setSingleStep(5)
        self.opacity.setPageStep(10)
        self.opacity_lbl = QLabel()
        self.opacity_lbl.setMinimumWidth(self.opacity_lbl.fontMetrics().horizontalAdvance("100%")
                                         + 4)
        self.opacity.valueChanged.connect(lambda v: self.opacity_lbl.setText(f"{v}%"))
        self.hide_capture = QCheckBox("Hide from screen capture and the taskbar")
        self.hide_capture.setToolTip(
            "You still see the app, but screenshots, recordings and screen sharing leave it "
            "out. Works with tools that respect this Windows setting; it can't stop a camera "
            "or special capture hardware.\n\nThe taskbar button goes away too. If you minimize "
            "the window, bring it back with the Show / minimize hotkey, or start the app again.")
        opacity_row = QHBoxLayout()
        opacity_row.addWidget(self.opacity, 1)
        opacity_row.addWidget(self.opacity_lbl)

        grid.addWidget(QLabel("Transcript & answer font"), 0, 0)
        grid.addWidget(self.font_size, 0, 1)
        grid.addWidget(self.timestamps, 1, 0, 1, 2)
        grid.addWidget(self.action_buttons, 2, 0, 1, 2)
        grid.addWidget(self.on_top, 3, 0, 1, 2)
        grid.addWidget(self.compact, 4, 0, 1, 2)
        grid.addWidget(QLabel("Compact opacity"), 5, 0)
        grid.addLayout(opacity_row, 5, 1)
        grid.addWidget(self.hide_capture, 6, 0, 1, 2)
        lay.addLayout(grid)

    def load(self, settings: Settings) -> None:
        d = settings.display
        self.font_size.setValue(d.font_size)
        self.on_top.setChecked(d.always_on_top)
        self.timestamps.setChecked(d.show_timestamps)
        self.action_buttons.setChecked(d.show_action_buttons)
        self.compact.setChecked(d.compact_mode)
        self.opacity.setValue(round(d.opacity * 100))
        self.opacity_lbl.setText(f"{self.opacity.value()}%")
        self.hide_capture.setChecked(d.hide_from_capture)

    def apply(self, settings: Settings) -> None:
        d = settings.display
        d.font_size = self.font_size.value()
        d.always_on_top = self.on_top.isChecked()
        d.show_timestamps = self.timestamps.isChecked()
        d.show_action_buttons = self.action_buttons.isChecked()
        d.compact_mode = self.compact.isChecked()
        d.opacity = self.opacity.value() / 100
        d.hide_from_capture = self.hide_capture.isChecked()

    def reset_defaults(self) -> None:
        self.load(Settings())


class SettingsPanel(QDialog):
    saved = Signal(object)  # Settings

    def __init__(self, settings: Settings, parent: QWidget | None = None,
                 capture=None, transcription=None, llm=None, hotkeys=None,
                 usage: UsageLog | None = None,
                 library: InterviewLibrary | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setModal(True)
        self._settings = copy.deepcopy(settings)

        self.sections: list[Section] = [
            ApiSection(llm),
            PromptSection(),
            AudioSection(capture),
            TranscriptionSection(transcription),
            HotkeysSection(hotkeys),
            DisplaySection(),
            UsageSection(usage),
            InterviewsSection(library),
            AboutSection(),
        ]

        self.nav = QListWidget()
        self.nav.setObjectName("settingsNav")
        self.nav.setIconSize(QSize(16, 16))
        self.nav.setFixedWidth(200)
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pages = QStackedWidget()
        for row, sec in enumerate(self.sections):
            item = QListWidgetItem(icons.icon(sec.icon, "muted"), sec.title)
            item.setSizeHint(QSize(0, 34))
            self.nav.addItem(item)
            page = QWidget()
            page_lay = QVBoxLayout(page)
            page_lay.setContentsMargins(18, 14, 18, 14)
            page_lay.setSpacing(10)
            header = QLabel(sec.title)
            header.setObjectName("pageTitle")
            page_lay.addWidget(header)
            page_lay.addWidget(sec, 1 if sec.expanding else 0)
            if not sec.expanding:
                page_lay.addStretch(1)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(page)
            self.pages.addWidget(scroll)
            sec.problems_changed.connect(lambda bad, i=row: self._mark_problem(i, bad))
            sec.load(self._settings)
        self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)
        # numbers don't need a page-wide field
        for spin in self.pages.findChildren(QAbstractSpinBox):
            spin.setMaximumWidth(180)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self.nav)
        body.addWidget(self.pages, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(16, 12, 16, 14)
        footer.setSpacing(10)
        self.reset_btn = QPushButton("Reset Section")
        self.save_btn = QPushButton("Save")
        self.save_btn.setObjectName("primary")
        self.save_btn.setDefault(True)
        self.save_btn.setToolTip("Apply the changes and close")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setToolTip("Close without applying changes made since the last Apply")
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setToolTip("Apply the changes and keep Settings open")
        for b in (self.reset_btn, self.save_btn, self.cancel_btn, self.apply_btn):
            b.setMinimumSize(*FOOTER_BUTTON)
            b.setAutoDefault(False)
        self.save_btn.setDefault(True)
        self.reset_btn.clicked.connect(self.reset_current_section)
        self.nav.currentRowChanged.connect(lambda _row: self._update_reset_button())
        self.cancel_btn.clicked.connect(self.reject)
        self.apply_btn.clicked.connect(self.apply_changes)
        self.save_btn.clicked.connect(self._save)
        footer.addWidget(self.reset_btn)
        footer.addStretch(1)
        footer.addWidget(self.save_btn)  # Windows order: OK, Cancel, Apply
        footer.addWidget(self.cancel_btn)
        footer.addWidget(self.apply_btn)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addLayout(body, 1)
        sep = QWidget()
        sep.setObjectName("separator")
        sep.setFixedHeight(1)
        lay.addWidget(sep)
        lay.addLayout(footer)

        titles = [sec.title for sec in self.sections]
        last = SECTION_RENAMES.get(settings.window.settings_panel_section,
                                   settings.window.settings_panel_section)
        self.nav.setCurrentRow(titles.index(last) if last in titles else 0)
        self._update_reset_button()
        self.setMinimumSize(*PANEL_MIN)
        size = settings.window.settings_panel_size
        w, h = size if len(size) == 2 else PANEL_DEFAULT
        self.resize(max(w, PANEL_MIN[0]), max(h, PANEL_MIN[1]))

    @property
    def current_section(self) -> Section:
        return self.sections[max(0, self.nav.currentRow())]

    def show_section(self, title: str) -> None:
        for i, sec in enumerate(self.sections):
            if sec.title == title:
                self.nav.setCurrentRow(i)

    def reset_current_section(self) -> None:
        self.current_section.reset_defaults()

    def _update_reset_button(self) -> None:
        sec = self.current_section
        self.reset_btn.setEnabled(sec.resettable)
        self.reset_btn.setToolTip(sec.reset_hint if sec.resettable else "")

    def _mark_problem(self, row: int, bad: bool) -> None:
        sec = self.sections[row]
        item = self.nav.item(row)
        if item is not None:
            item.setIcon(icons.icon(sec.icon, STATUS_COLORS[Status.ERROR] if bad else "muted"))
            item.setToolTip("Needs attention" if bad else "")

    def remember_view(self, window_state) -> None:
        """Store size and last section so the panel reopens the same way."""
        window_state.settings_panel_size = [self.width(), self.height()]
        window_state.settings_panel_section = self.current_section.title

    def apply_changes(self) -> None:
        """Apply every section now; the app gets its own copy (later edits don't leak)."""
        for sec in self.sections:
            sec.apply(self._settings)
        self.remember_view(self._settings.window)
        self.saved.emit(copy.deepcopy(self._settings))

    def _save(self) -> None:
        self.apply_changes()
        self.accept()
