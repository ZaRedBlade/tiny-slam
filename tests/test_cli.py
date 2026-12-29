import json
import os
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

from tinyslam import cli


class CliTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def run_cli(self, argv):
        buf = StringIO()
        with redirect_stdout(buf):
            status = cli.main(argv)
        return status, buf.getvalue()

    def test_room_scene_writes_a_png(self):
        out = os.path.join(self.dir, "room.png")
        status, text = self.run_cli(["map", "--scene", "room", "--out", out])
        self.assertEqual(status, 0)
        self.assertIn("map written to", text)
        with open(out, "rb") as fh:
            data = fh.read()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")

    def test_scale_changes_the_pixel_size(self):
        small = os.path.join(self.dir, "small.png")
        large = os.path.join(self.dir, "large.png")
        self.run_cli(["map", "--scene", "corridor", "--out", small, "--scale", "1"])
        self.run_cli(["map", "--scene", "corridor", "--out", large, "--scale", "4"])
        with open(small, "rb") as fh:
            w_small = struct.unpack(">I", fh.read(20)[16:20])[0]
        with open(large, "rb") as fh:
            w_large = struct.unpack(">I", fh.read(20)[16:20])[0]
        self.assertEqual(w_large, w_small * 4)

    def test_json_summary_has_the_counts(self):
        out = os.path.join(self.dir, "map.png")
        status, text = self.run_cli(["map", "--scene", "room", "--out", out, "--json"])
        self.assertEqual(status, 0)
        data = json.loads(text)
        self.assertEqual(data["scene"], "room")
        self.assertEqual(set(data["counts"]), {"free", "occupied", "unknown"})
        self.assertAlmostEqual(
            data["free_pct"] + data["occupied_pct"] + data["unknown_pct"], 100.0, delta=0.1)

    def test_a_negative_resolution_is_refused(self):
        status, _ = self.run_cli(["map", "--out", os.path.join(self.dir, "x.png"),
                                  "--resolution", "0"])
        self.assertEqual(status, 2)

    def test_an_unknown_scene_is_refused(self):
        with self.assertRaises(SystemExit):
            self.run_cli(["map", "--scene", "garden", "--out", os.path.join(self.dir, "x.png")])


if __name__ == "__main__":
    unittest.main()
