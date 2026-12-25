"""Olay yolu: ses/karar thread'leri olay bırakır, SSE bağlantıları okur.

publish() ASLA beklemez: her abonenin sınırlı kuyruğuna put_nowait; kuyruk
doluysa (tarayıcı yavaş) olay o abone için atılır ve sayılır. Kilit yalnızca
abone listesi ve geçmiş için O(1) işlerde tutulur.
"""

import queue
import threading
from collections import deque


class Subscriber:
    def __init__(self, maxsize: int):
        self.queue = queue.Queue(maxsize=maxsize)
        self.dropped = 0  # bu abone için atılan olay sayısı


class EventBus:
    def __init__(self, maxsize: int = 1000, history: int = 5000):
        self.maxsize = maxsize
        self._lock = threading.Lock()
        self._subs: set = set()
        self._history = deque(maxlen=history)  # yeni bağlanan sayfa bu oturumu baştan görsün
        self._seq = 0

    def publish(self, record: dict, keep: bool = True) -> None:
        """keep=False: geçmişe yazılmaz (ör. ses seviyesi; sık gelir ve sonradan
        bağlanan sayfa için gerekli değil, oturum olaylarını geçmişten itmesin)."""
        with self._lock:
            self._seq += 1
            item = (self._seq, record)
            if keep:
                self._history.append(item)
            subs = tuple(self._subs)
        for sub in subs:
            try:
                sub.queue.put_nowait(item)
            except queue.Full:
                sub.dropped += 1  # tarayıcı yetişemiyor: olay atılır, yayıncı beklemez

    def reset(self) -> None:
        """Yeni oturum: geçmiş temizlenir, sayfalara 'ui_reset' gider."""
        with self._lock:
            self._history.clear()
        self.publish({"event": "ui_reset"})

    def subscribe(self) -> tuple:
        """(abone, şimdiye kadarki geçmiş). Geçmiş ile canlı olaylar
        arasında kayıp ya da tekrar yok (aynı kilit altında)."""
        sub = Subscriber(self.maxsize)
        with self._lock:
            self._subs.add(sub)
            history = list(self._history)
        return sub, history

    def unsubscribe(self, sub: Subscriber) -> None:
        with self._lock:
            self._subs.discard(sub)

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subs)
