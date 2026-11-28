"""Keep the original main scripts and corpus files unchanged."""
import hashlib
from pathlib import Path
import unittest

EXPECTED = {'data/BIO.txt': '0baafbbadf785fd99f7f70d13909996bf12611d5b13ed381831abe1a7efd8bad', 'data/BIO_public.txt': '8ddc94d3c0dd8059dd2b9b232047ef94f4f4fa9782120f268eb323a1490a7b3a', 'data/CS.txt': 'e54bf620d1efbdf816622ef022a7b7df8cf818783f82ec615b4f14f91c978bd3', 'data/CS_public.txt': '70e07153a484c1996b973c5f08d1e24014300dc419533957be9b4cf9ea95b8d3', 'game1.py': '867663467a7eaa8a4fa72d23fe39ad8c7337db2b80289368d4bb1c9a6a3bdcb1', 'game1_v2.py': '536cddb6b7c8afa2f15efb40c22463aed2fd0f5772376490f2c897c49063c92d', 'game2.py': '7a4cf13ac8ac094d7bfc06a39b7f64ae5356fe5ec90fc8323f70aa8066e95913', 'game2_v2.py': '041dee741c478a925aa46ae51c4bdd93777d7aade1567c1e0d2a8e4c4bddca08', 'game3.py': 'f6792c31e06d16ab6dad92c53fbab33a8c8e267a832dcf8cd3674c51141c091f', 'rag_leak_sim.py': '604d3feecc5d6aa3a82ea2e37470be6b15ac4a0af2326c18fb13bf4e23d28a04'}

class OriginalCodeTests(unittest.TestCase):
    def test_main_files_are_unchanged(self):
        for path, expected in EXPECTED.items():
            with self.subTest(path=path):
                self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), expected)
