"""A result table on screen: a model over the table's frame, each cell's text made when it is drawn.

A result window's tables (a dataset's Data, a fit's Coefficients, ...) were filled with one ``QTableWidgetItem`` per
cell, made before the window opened: a 36,000 × 16 panel took 17 seconds to show, and a 240,000 × 64 one did not
finish. ``FrameModel`` keeps the frame and formats a cell only when the view asks for it (as the spreadsheet's
``sheet_qt.DataModel`` does), so a window opens in the same time whatever the number of rows.

``FrameGrid`` is the view. It keeps the calls code and tests made on the table widget (``item(r, c)``, ``rowCount``,
``horizontalHeaderItem``, ``verticalHeaderItem``, ``visualItemRect``, ``setRangeSelected``), each answered from the
model: ``item(r, c).text()`` is the cell as shown and ``item(r, c).data(UserRole)`` the number it holds, for copying at
full precision.
"""

from __future__ import annotations

from typing import Any

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

__all__ = ["FrameGrid", "FrameModel"]

_RIGHT = int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
_LEFT = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)


def _numeric_column(values: Any) -> bool:
    """A column of numbers, or of text that reads as numbers (missing values aside): right-aligned. A column of
    floats or integers is decided by its type, not cell by cell."""
    import numpy as np

    from ..summary_layout import is_numberish

    kind = getattr(values.dtype, "kind", "O")
    if kind in "iuc":
        return len(values) > 0
    if kind == "f":
        return bool(len(values)) and not bool(np.isnan(values).all())
    if kind == "b":
        return False
    present = [v for v in values if v is not None and not (isinstance(v, float) and v != v)]
    return bool(present) and all(is_numberish(v) for v in present)


class FrameModel(QtCore.QAbstractTableModel):
    """A table's frame, read only: four decimals on screen (``qt._cell``; "<0.0001" in a p-value column), the number
    itself under ``UserRole``; numbers right-aligned, headers too; each header's full text in its tooltip. The rows can
    be shown sorted (``set_order``) without changing the frame: the row headings stay each row's own."""

    def __init__(self, frame: Any, labels: list[str] | None = None, parent: Any = None) -> None:
        super().__init__(parent)
        from .qt import _is_p_column

        self.frame = frame
        self.headers = [str(c) for c in frame.columns]
        self.labels = labels  # the row headings; None: 1, 2, 3, ... as a table widget numbers them
        self.values = [frame.iloc[:, c].to_numpy() for c in range(frame.shape[1])]
        self.p_columns = {c for c, name in enumerate(self.headers) if _is_p_column(name)}
        self.numeric = {c for c, values in enumerate(self.values) if _numeric_column(values)}
        self.order: Any = None  # the frame's row shown at each row (sorted), or None: the frame's order
        self.separators: set[int] = set()  # the frame's rows a line is drawn above (a heatmap's groups: Table.separators)

    # -- the frame
    def row_of(self, row: int) -> int:
        """The frame's row shown at ``row``."""
        return int(self.order[row]) if self.order is not None else row

    def value(self, row: int, column: int) -> Any:
        return self.values[column][self.row_of(row)]

    def text(self, row: int, column: int) -> str:
        from .qt import _cell

        return _cell(self.value(row, column), column in self.p_columns)

    def number(self, row: int, column: int) -> Any:
        """The number the cell holds (an int or a float), for copying at full precision; None for text."""
        from .qt import _is_number

        value = self.value(row, column)
        if not _is_number(value):
            return None
        import numpy as np

        return int(value) if isinstance(value, (int, np.integer)) else float(value)

    def label(self, row: int) -> str:
        r = self.row_of(row)
        return self.labels[r] if self.labels is not None else str(r + 1)

    def ruled_rows(self) -> list[int]:
        """The rows shown with a line above them: the separators, in the frame's own order only (sorted, the groups
        are no longer together, so no line is drawn)."""
        if self.order is not None:
            return []
        return sorted(r for r in self.separators if 0 < r < len(self.frame))

    def set_order(self, order: Any) -> None:
        """Show the frame's rows in this order (positions), or in their own (None)."""
        self.beginResetModel()
        self.order = None if order is None else [int(i) for i in order]
        self.endResetModel()

    # -- Qt model
    def rowCount(self, parent: Any = QtCore.QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self.frame)

    def columnCount(self, parent: Any = QtCore.QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self.headers)

    def data(self, index: QtCore.QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        r, c = index.row(), index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return self.text(r, c)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return _RIGHT if c in self.numeric else None
        if role == Qt.ItemDataRole.UserRole:
            return self.number(r, c)
        return None

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole) -> Any:  # noqa: N802
        if orientation == Qt.Orientation.Horizontal:
            if not 0 <= section < len(self.headers):
                return None
            if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):  # a shortened header reads in full
                return self.headers[section]
            if role == Qt.ItemDataRole.TextAlignmentRole and section in self.numeric:
                return _RIGHT
            return None
        if role == Qt.ItemDataRole.DisplayRole and 0 <= section < len(self.frame):
            return self.label(section)
        return None

    def flags(self, index: QtCore.QModelIndex) -> Qt.ItemFlag:
        return Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled


class _Cell:
    """A cell of a ``FrameGrid``, answering as a ``QTableWidgetItem`` does."""

    __slots__ = ("grid", "r", "c")

    def __init__(self, grid: FrameGrid, r: int, c: int) -> None:
        self.grid, self.r, self.c = grid, r, c

    def row(self) -> int:
        return self.r

    def column(self) -> int:
        return self.c

    def index(self) -> QtCore.QModelIndex:
        return self.grid.model().index(self.r, self.c)

    def text(self) -> str:
        return self.grid.model().text(self.r, self.c)

    def data(self, role: int) -> Any:
        return self.grid.model().data(self.index(), role)

    def textAlignment(self) -> int:  # noqa: N802
        return self.grid.model().data(self.index(), Qt.ItemDataRole.TextAlignmentRole) or _LEFT

    def toolTip(self) -> str:  # noqa: N802
        return self.grid.model().data(self.index(), Qt.ItemDataRole.ToolTipRole) or ""

    def isSelected(self) -> bool:  # noqa: N802
        return self.grid.selectionModel().isSelected(self.index())

    def setSelected(self, selected: bool) -> None:  # noqa: N802
        flag = QtCore.QItemSelectionModel.SelectionFlag
        self.grid.selectionModel().select(self.index(), flag.Select if selected else flag.Deselect)


class _Header:
    """A header section of a ``FrameGrid``, answering as a header ``QTableWidgetItem`` does."""

    __slots__ = ("grid", "section", "orientation")

    def __init__(self, grid: FrameGrid, section: int, orientation: Qt.Orientation) -> None:
        self.grid, self.section, self.orientation = grid, section, orientation

    def _data(self, role: Any) -> Any:
        return self.grid.model().headerData(self.section, self.orientation, role)

    def text(self) -> str:
        return str(self._data(Qt.ItemDataRole.DisplayRole) or "")

    def toolTip(self) -> str:  # noqa: N802
        return str(self._data(Qt.ItemDataRole.ToolTipRole) or "")

    def textAlignment(self) -> int:  # noqa: N802
        return self._data(Qt.ItemDataRole.TextAlignmentRole) or int(Qt.AlignmentFlag.AlignCenter)


class _RuledHeader(QtWidgets.QHeaderView):
    """The row headings, with the grid's lines between a heatmap's groups carried across them."""

    def paintSection(self, painter: Any, rect: QtCore.QRect, section: int) -> None:  # noqa: N802
        super().paintSection(painter, rect, section)
        model = self.model()
        if isinstance(model, FrameModel) and section in model.ruled_rows():
            from PySide6.QtGui import QPalette, QPen

            painter.save()
            pen = QPen(self.palette().color(QPalette.ColorRole.Text))
            pen.setWidth(2)
            painter.setPen(pen)
            painter.drawLine(rect.left(), rect.top(), rect.right(), rect.top())
            painter.restore()


class FrameGrid(QtWidgets.QTableView):
    """A result table's view over a ``FrameModel``, with the table widget's calls (see the module's docstring)."""

    def __init__(self, model: FrameModel | None = None, parent: Any = None) -> None:
        super().__init__(parent)
        header = _RuledHeader(Qt.Orientation.Vertical, self)
        header.setSectionsClickable(True)  # as the table view's own: a heading selects its row
        header.setHighlightSections(True)
        self.setVerticalHeader(header)
        if model is not None:
            self.setModel(model)

    def rowCount(self) -> int:  # noqa: N802
        return self.model().rowCount() if self.model() is not None else 0

    def paintEvent(self, event: Any) -> None:  # noqa: N802
        """The cells, then a line above each ruled row (between a heatmap's groups), in the text's colour."""
        super().paintEvent(event)
        model = self.model()
        rows = model.ruled_rows() if isinstance(model, FrameModel) else []
        if not rows:
            return
        from PySide6.QtGui import QPainter, QPalette, QPen

        painter = QPainter(self.viewport())
        pen = QPen(self.palette().color(QPalette.ColorRole.Text))
        pen.setWidth(2)
        painter.setPen(pen)
        right = self.viewport().width()
        for row in rows:
            if self.isRowHidden(row):
                continue
            y = self.rowViewportPosition(row)
            if 0 <= y <= self.viewport().height():
                painter.drawLine(0, y, right, y)
        painter.end()

    def columnCount(self) -> int:  # noqa: N802
        return self.model().columnCount() if self.model() is not None else 0

    def item(self, row: int, column: int) -> _Cell | None:
        if 0 <= row < self.rowCount() and 0 <= column < self.columnCount():
            return _Cell(self, row, column)
        return None

    def horizontalHeaderItem(self, column: int) -> _Header | None:  # noqa: N802
        return _Header(self, column, Qt.Orientation.Horizontal) if 0 <= column < self.columnCount() else None

    def verticalHeaderItem(self, row: int) -> _Header | None:  # noqa: N802
        """A row's heading; None for a table without row labels (shown numbered 1, 2, 3), as a table widget's."""
        labelled = self.model() is not None and self.model().labels is not None
        return _Header(self, row, Qt.Orientation.Vertical) if labelled and 0 <= row < self.rowCount() else None

    def visualItemRect(self, item: _Cell) -> QtCore.QRect:  # noqa: N802
        return self.visualRect(item.index())

    def setRangeSelected(self, selection: Any, select: bool) -> None:  # noqa: N802
        """Select (or clear) a ``QTableWidgetSelectionRange`` of cells."""
        model = self.model()
        block = QtCore.QItemSelection(model.index(selection.topRow(), selection.leftColumn()),
                                      model.index(selection.bottomRow(), selection.rightColumn()))
        flag = QtCore.QItemSelectionModel.SelectionFlag
        self.selectionModel().select(block, flag.Select if select else flag.Deselect)

    def selectedItems(self) -> list[_Cell]:  # noqa: N802
        return [_Cell(self, i.row(), i.column()) for i in self.selectedIndexes()]

