"""Checks that image, audio and video explanations come from the models.

Run from backend/: python -m unittest discover tests
Audio tests build the network with random weights: they verify the mathematics of the
explanation, which does not depend on the training, without needing the checkpoint.
"""

import base64
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services import audio, image, video  # noqa: E402
from services.attribution import overlay, supporting_cells  # noqa: E402


def decode(picture: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(picture))))


class Overlay(unittest.TestCase):
    GRAY = np.full((64, 64, 3), 128, dtype=np.uint8)

    def test_colour_follows_the_sign(self):
        grid = np.zeros((4, 4))
        grid[0, 0], grid[3, 3] = 1.0, -1.0
        picture = decode(overlay(self.GRAY, grid, 1.0)).astype(int)
        self.assertGreater(picture[4, 4, 0], picture[4, 4, 2])
        self.assertGreater(picture[60, 60, 2], picture[60, 60, 0])

    def test_null_map_leaves_the_image_unchanged(self):
        picture = decode(overlay(self.GRAY, np.zeros((4, 4)), 1.0)).astype(int)
        self.assertLessEqual(np.abs(picture - 128).max(), 2)

    def test_supporting_cells_never_include_opposing_regions(self):
        grid = np.full((7, 7), -1.0)
        grid[2, 2] = 3.0
        self.assertEqual(supporting_cells(grid, towards_ai=True).sum(), 1)
        self.assertFalse(supporting_cells(grid, towards_ai=False)[2, 2])


class VideoPipeline(unittest.TestCase):
    def write_video(self, folder: str, count: int) -> str:
        """Each frame has its own grey level, so that a frame can be recognised once decoded."""
        path = str(Path(folder) / "clip.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for index in range(count):
            writer.write(np.full((48, 64, 3), index * 2, dtype=np.uint8))
        writer.release()
        return path

    def test_both_reading_modes_return_the_same_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_video(folder, 100)
            read, duration = video.read_frames(path)
            with mock.patch.object(video, "SEQUENTIAL_LIMIT", 0):
                sought, _ = video.read_frames(path)
        self.assertEqual(duration, 10.0)
        self.assertEqual(len(read), video.SEARCHED_FRAMES)
        for (time, frame), (other_time, other) in zip(read, sought):
            self.assertEqual(time, other_time)
            self.assertAlmostEqual(frame.mean(), time * 10 * 2, delta=2)
            self.assertAlmostEqual(frame.mean(), other.mean(), delta=1)

    def test_video_without_face_is_refused_instead_of_scored(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(video, "load_model"),
            self.assertRaisesRegex(video.VideoDecodeError, "visage"),
        ):
            video.predict_video(self.write_video(folder, 40))

    def test_selected_faces_are_spread_over_the_video(self):
        faces = [(float(i), None) for i in range(32)]
        self.assertEqual([t for t, _ in video.select_faces(faces)], [2, 6, 10, 14, 18, 22, 26, 30])
        self.assertEqual(video.select_faces(faces[:5]), faces[:5])

    def test_occlusion_finds_the_region_a_model_depends_on(self):
        """With a stand-in reading only one corner, only this corner may matter."""

        def corner_only(faces):
            return faces[:, :56, :56].mean(axis=(1, 2, 3)) / 25 - 5

        face = np.zeros((224, 224, 3), dtype=np.uint8)
        face[:56, :56] = 250
        with (
            mock.patch.object(video, "load_model"),
            mock.patch.object(video, "read_frames", return_value=([], 4.0)),
            mock.patch.object(video, "find_faces", return_value=[(1.0, face), (2.0, face)]),
            mock.patch.object(video, "score_faces", side_effect=corner_only),
        ):
            result = video.predict_video("unused.mp4")
        check = result["explanation"]["check"]
        self.assertEqual(result["label"], "probablement généré")
        self.assertEqual(check["masked_share"], round(1 / 16, 3))
        self.assertLess(check["score_after"], 0.1)
        self.assertEqual(result["frames"][0]["score"], check["score_before"])

    @unittest.skipIf(None in video.checkpoint_paths().values(), "modèle vidéo non installé")
    def test_installed_model_scores_a_face_the_same_way_in_any_batch(self):
        faces = np.random.default_rng(0).integers(0, 255, (3, 224, 224, 3), dtype=np.uint8)
        margins = video.score_faces(faces)
        self.assertEqual(margins.shape, (3,))
        self.assertAlmostEqual(float(video.score_faces(faces[2:])[0]), float(margins[2]), places=3)


class AudioExplanation(unittest.TestCase):
    def test_influence_is_the_measured_change_and_padding_is_flagged(self):
        class _DummyWaveformModel(torch.nn.Module):
            def forward(self, wavs: torch.Tensor) -> torch.Tensor:
                # Reads energy of the first half-second strongly + weak energy elsewhere
                return (wavs[:, :8000].abs().mean(dim=1) * 4.0) - 0.5

        torch.manual_seed(0)
        network = _DummyWaveformModel().eval()
        sound = torch.randn(int(1.5 * audio.TARGET_SR)) * 0.1
        with (
            mock.patch.object(audio, "load_audio_model", return_value=(network, 0.5)),
            mock.patch.object(audio, "load_waveform", return_value=(sound, 1.5)),
        ):
            explanation = audio.predict_audio("unused.wav")["explanation"]

        chunk = audio._normalize_window(audio._slice_windows(sound)[0][2])
        hidden = chunk.clone()
        hidden[:8000] = 0.0
        with torch.inference_mode():
            expected = float(network(chunk[None])[0] - network(hidden[None])[0])
        self.assertAlmostEqual(explanation["times"][0]["contribution"], expected, places=3)
        self.assertEqual([t["padding"] for t in explanation["times"]], [False] * 3 + [True] * 5)
        self.assertEqual(len(explanation["bands"]), audio.FREQ_BANDS)
        self.assertAlmostEqual(explanation["bands"][-1]["hz_max"], 8000, delta=1)


class ImageExplanation(unittest.TestCase):
    def test_occlusion_finds_the_region_a_model_depends_on(self):
        """With a stand-in model reading only one corner, only this corner may matter."""
        pixels = np.random.default_rng(0).random((224, 224, 3), dtype=np.float32) * 0.2
        pixels[:56, :56] = 1.0

        def corner_only(_session, picture):
            return float(picture[:56, :56].mean() * 10)

        with mock.patch.object(image, "fake_margin", side_effect=corner_only):
            influence = image.occlusion_map(None, pixels, corner_only(None, pixels))
        self.assertGreater(influence[0, 0], 1.0)
        np.testing.assert_allclose(influence[3:, 3:], 0, atol=1e-6)

    def test_unreadable_file_is_rejected(self):
        with self.assertRaises(image.ImageDecodeError):
            image.predict_image(__file__)


if __name__ == "__main__":
    unittest.main()
