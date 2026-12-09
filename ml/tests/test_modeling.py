import csv
import tempfile
import unittest
from pathlib import Path

from src.modeling import load_or_train_model, predict_url


class ModelingTests(unittest.TestCase):
    def test_trains_saves_reloads_and_predicts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            csv_path = root / "training.csv"
            artifact_path = root / "url_model.joblib"

            with csv_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["URL", "label"])
                for index in range(120):
                    if index % 2 == 0:
                        url = (
                            f"http://verify-{index}.login-example.invalid/"
                            f"account?id={index}%40"
                        )
                        label = 0
                    else:
                        url = (
                            f"https://www.library-{index}.example.org/"
                            f"articles/{index}"
                        )
                        label = 1
                    writer.writerow([url, label])

            trained = load_or_train_model(csv_path, artifact_path)
            loaded = load_or_train_model(csv_path, artifact_path)
            prediction = predict_url(
                "http://verify-login.example.invalid/account?id=123",
                loaded,
            )

            self.assertTrue(artifact_path.is_file())
            self.assertEqual(trained.dataset_rows, 120)
            self.assertGreater(trained.train_rows, 0)
            self.assertGreater(trained.test_rows, 0)
            self.assertGreaterEqual(trained.metrics["accuracy"], 0.0)
            self.assertLessEqual(trained.metrics["accuracy"], 1.0)
            self.assertEqual(
                trained.metrics["confusion_matrix_labels"],
                ["Phishing", "Legitimate"],
            )
            self.assertAlmostEqual(
                prediction.phishing_probability
                + prediction.legitimate_probability,
                1.0,
            )
            self.assertIn(prediction.label, {"Phishing", "Legitimate"})


if __name__ == "__main__":
    unittest.main()
