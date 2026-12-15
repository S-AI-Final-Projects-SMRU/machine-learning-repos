import sys
import unittest

sys.path.insert(
    0,
    "projects/algorithms/Smart Home Device Efficiency/course-checks/r43-t010"
)

from pipeline import load_fixture, fit_model, predict


class MutationCheck(unittest.TestCase):
    def test_wrong_expected_prediction_is_rejected(self):
        fixture = load_fixture(
            "projects/algorithms/Smart Home Device Efficiency/"
            "course-checks/r43-t010/fixture.json"
        )

        training = fixture["records"][:4]
        model = fit_model(training, seed=42)

        result = predict(
            model,
            [{"record_id": "r6", "x1": 5, "x2": 1}]
        )

        # Deliberately incorrect expected result.
        self.assertEqual(result, [999])


if __name__ == "__main__":
    unittest.main(verbosity=2)
