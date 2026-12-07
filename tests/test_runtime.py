"""Écritures du canal IPC avec de vrais pipes, sans lancer de script généré."""

import os
import time
import unittest
from unittest.mock import patch

from slm.python_runtime import _write_before


class ChannelTests(unittest.TestCase):
    def setUp(self):
        reader, writer = os.pipe()
        self.reader = self.enterContext(os.fdopen(reader, "rb", buffering=0))
        self.writer = self.enterContext(os.fdopen(writer, "wb", buffering=0))

    def test_partial_writes_and_retry_after_blocking(self):
        write = os.write
        attempts = []

        def partial(fd, data):
            attempts.append(bytes(data))
            if len(attempts) == 1:
                raise BlockingIOError
            return write(fd, data[:2])

        with patch("slm.python_runtime.os.write", side_effect=partial):
            self.assertTrue(_write_before(self.writer, b"abcdef", time.monotonic() + 1))
        self.assertEqual(self.reader.read(6), b"abcdef")

    def test_expired_deadline_and_blocked_channel(self):
        for size, delay in ((1, -1), (1_000_000, 0.05)):
            with self.subTest(size=size, delay=delay):
                started = time.monotonic()
                self.assertFalse(_write_before(self.writer, b"x" * size, started + delay))
                self.assertLess(time.monotonic() - started, 1)
