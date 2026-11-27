from PyQt5.QtWidgets import QStackedWidget


class CurrentPageStack(QStackedWidget):
    """Size the scrollable workflow to its visible page, including wrapped text."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.currentChanged.connect(self.updateGeometry)

    def sizeHint(self):
        page = self.currentWidget()
        return page.sizeHint() if page is not None else super().sizeHint()

    def minimumSizeHint(self):
        page = self.currentWidget()
        if page is None:
            return super().minimumSizeHint()
        return page.minimumSizeHint().expandedTo(page.minimumSize())

    def heightForWidth(self, width):
        page = self.currentWidget()
        if page is None:
            return super().heightForWidth(width)
        # Use the compact height so inner scrollable settings can shrink.
        # QStackedLayout otherwise takes the tallest hint of every hidden page.
        layout = page.layout()
        height = layout.minimumHeightForWidth(width) if layout is not None else -1
        return max(height, self.minimumSizeHint().height())
