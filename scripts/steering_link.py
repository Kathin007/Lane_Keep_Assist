"""
steering_link.py - sends the steering angle to the steering controller as  S:<angle>\\n  (+ = right).

A background thread repeats the newest angle at a fixed rate, also while it is constant, so the receiver can treat
silence as a fault. If the vision loop stops giving new angles, the wheels are returned gradually to straight.
"""
import threading
import time


class SteeringLink:
    def __init__(self, port, ratio, link, max_rate_dps):
        """port: an open serial port, or anything with write() and close()."""
        self.port, self.ratio, self.rate = port, ratio, max_rate_dps
        self.period, self.stale = 1.0 / link["send_hz"], link["stale_s"]
        self.angle, self.stamp = 0.0, time.monotonic()
        self.error = None
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    @classmethod
    def open(cls, port, ratio, link, max_rate_dps):
        import serial
        return cls(serial.Serial(port, link["baud_rate"], timeout=0.1, write_timeout=0.1), ratio, link, max_rate_dps)

    def set(self, wheel_deg):
        """New road-wheel angle. Raises if the link has failed, so the drive loop cannot carry on unnoticed."""
        if self.error:
            raise RuntimeError(f"steering link failed: {self.error}")
        with self.lock:
            self.angle, self.stamp = float(wheel_deg), time.monotonic()

    def _straighten(self):
        step = self.rate * self.period
        self.angle -= min(max(self.angle, -step), step)

    def _loop(self):
        while not self.stop.is_set():
            with self.lock:
                if time.monotonic() - self.stamp > self.stale:
                    self._straighten()
                angle = self.angle
            try:
                self.port.write(f"S:{angle * self.ratio:.2f}\n".encode())
            except Exception as e:
                self.error = e
                return
            self.stop.wait(self.period)

    def close(self):
        """Bring the wheels back to straight, then close the port."""
        with self.lock:
            self.stamp = float("-inf")
        while self.angle and self.thread.is_alive():
            time.sleep(self.period)
        time.sleep(2 * self.period)
        self.stop.set()
        self.thread.join(timeout=1.0)
        self.port.close()
