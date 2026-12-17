import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from FrontEnd import app as site


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.client = site.app.test_client()
        self.assertEqual(self.client.get("/home").status_code, 200)
        with self.client.session_transaction() as session:
            self.csrf = session["csrf"]

    def test_model_required(self):
        with patch.object(site, "predict", None):
            self.assertIn(b"disabled", self.client.get("/home").data)
            self.assertEqual(self.client.post("/prediction", data={"csrf": self.csrf}).status_code, 503)

    def test_accounts(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(site.app, "instance_path", folder):
            form = dict(name="Test", email="local@example.invalid", password="local-test",
                        c_password="local-test", csrf=self.csrf)
            self.assertEqual(self.client.post("/register", data=form).status_code, 302)
            self.assertIn(b"Logout", self.client.post("/login", data=form, follow_redirects=True).data)
            self.client.get("/logout")
            self.assertNotIn(b"Logout", self.client.get("/home").data)

    def test_word_removal(self):
        with patch.object(site, "predict", return_value=[.75, .5, .875]) as model:
            response = self.client.post("/prediction", data=dict(text="one two one", csrf=self.csrf))
            model.assert_called_once_with(["one two one", "two", "one one"])
            self.assertIn(b"75.00%", response.data)
            self.assertIn(b"-12.5", response.data)

    def test_invalid_submission(self):
        self.assertEqual(self.client.post("/prediction").status_code, 400)
        with patch.object(site, "predict") as model:
            self.assertEqual(self.client.post("/prediction", data=dict(text="!", csrf=self.csrf)).status_code, 422)
            model.assert_not_called()

    def test_reported_metrics(self):
        data = json.loads((Path(__file__).parent / "results/validation.json").read_text())
        (tn, fp), (fn, tp) = data["confusion_matrix"]
        self.assertEqual(tn + fp + fn + tp, data["held_out"])
        self.assertEqual((tn + tp) / data["held_out"], data["accuracy"])


if __name__ == "__main__":
    unittest.main()

