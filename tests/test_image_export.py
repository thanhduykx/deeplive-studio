import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from modules import core, globals as settings


class ImageExportTest(unittest.TestCase):
    def test_failed_second_processor_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(vars(settings)):
            folder = Path(directory)
            source, target, output = (folder / filename for filename in ("source.png", "target.png", "output.png"))
            source.write_bytes(b"source")
            target.write_bytes(b"target")
            output.write_bytes(b"previous output")
            settings.source_path, settings.target_path, settings.output_path = map(str, (source, target, output))
            settings.headless = True

            def write_stage(_source, _target, staging):
                Path(staging).write_bytes(b"processed")
                return True

            first = Mock(NAME="first", process_image=write_stage)
            second = Mock(NAME="second")
            second.process_image.return_value = False
            with patch.object(core, "get_frame_processors_modules", return_value=[first, second]), \
                    patch.object(core, "release_resources"), patch.object(core, "update_status") as status:
                core._export_image(time.time())
                status.assert_any_call("Processing to image failed!")
            self.assertEqual(output.read_bytes(), b"previous output")
            self.assertFalse(list(folder.glob(".dlc-*")))

            with patch.object(core, "get_frame_processors_modules", return_value=[first]), \
                    patch.object(core, "release_resources"), patch.object(core, "update_status") as status:
                core._export_image(time.time())
                self.assertTrue(status.call_args.args[0].startswith("Processing to image succeed!"))
            self.assertEqual(output.read_bytes(), b"processed")
            self.assertEqual(target.read_bytes(), b"target")
            self.assertFalse(list(folder.glob(".dlc-*")))

    def test_rejects_source_as_output_before_processing(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(vars(settings)):
            source = Path(directory) / "source.png"
            source.write_bytes(b"original")
            settings.source_path = settings.output_path = str(source)
            settings.target_path = str(Path(directory) / "target.png")
            with patch.object(core, "get_frame_processors_modules") as processors, \
                    patch.object(core, "update_status") as status:
                core._export_image(time.time())
                processors.assert_not_called()
                status.assert_called_once_with("Choose an output file different from the source and target")
            self.assertEqual(source.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()
