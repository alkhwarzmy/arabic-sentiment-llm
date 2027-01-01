import unittest

from arabic_sentiment.corpus import verify


class CorpusTests(unittest.TestCase):
    def test_checksum_rejects_changed_payload(self):
        expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        verify(b"abc", expected)
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify(b"abcd", expected)
