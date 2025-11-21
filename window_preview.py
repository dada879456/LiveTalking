import cv2
from threading import Event, Lock
from typing import Optional


class PreviewWindow:
    """
    Lightweight OpenCV preview window that can be updated from any thread.
    Designed for quick desktop monitoring or screen-capture integrations.
    """

    def __init__(
        self,
        title: str = "LiveTalking Preview",
        width: Optional[int] = None,
        height: Optional[int] = None,
    ):
        self.title = title
        self.width = width
        self.height = height
        self._opened = False
        self._lock = Lock()
        self._closed_event = Event()

    def show(self, frame) -> bool:
        """
        Display a frame. Returns False when the window has been closed by user.
        """
        with self._lock:
            if not self._opened:
                cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
                if self.width and self.height:
                    cv2.resizeWindow(self.title, self.width, self.height)
                self._opened = True

            cv2.imshow(self.title, frame)
            key = cv2.waitKey(1) & 0xFF
            # ESC or Q closes the window
            if key in (27, ord("q")):
                self.close()
                return False
            if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                self.close()
                return False
            return True

    def close(self):
        with self._lock:
            if self._opened:
                cv2.destroyWindow(self.title)
                cv2.waitKey(1)
                self._opened = False
                self._closed_event.set()

    def wait_closed(self, timeout: Optional[float] = None) -> bool:
        return self._closed_event.wait(timeout=timeout)

