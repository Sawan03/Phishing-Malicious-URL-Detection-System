import unittest

from src.url_features import FEATURE_COLUMNS, extract_url_features


class UrlFeaturesTests(unittest.TestCase):
    def test_extracts_features_for_full_and_scheme_less_urls(self):
        https_features = extract_url_features(
            "https://login.example.com/account?id=42&next=%2F"
        )
        plain_features = extract_url_features("example.org/path")

        self.assertEqual(tuple(https_features), FEATURE_COLUMNS)
        self.assertEqual(https_features["is_https"], 1.0)
        self.assertEqual(https_features["subdomain_count"], 1.0)
        self.assertEqual(https_features["query_parameter_count"], 2.0)
        self.assertEqual(https_features["percent_count"], 1.0)
        self.assertEqual(plain_features["is_https"], 1.0)
        self.assertEqual(plain_features["host_length"], len("example.org"))
        self.assertEqual(
            extract_url_features("http://example.org/path")["is_https"],
            0.0,
        )

    def test_rejects_empty_non_http_and_hostless_values(self):
        for value in ("", "javascript:alert(1)", "https://"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    extract_url_features(value)

    def test_detects_ip_literal_and_punycode(self):
        ip_features = extract_url_features("http://192.0.2.1/login")
        punycode_features = extract_url_features(
            "https://xn--e1afmkfd.example/path"
        )

        self.assertEqual(ip_features["is_ip_address"], 1.0)
        self.assertEqual(punycode_features["has_punycode"], 1.0)


if __name__ == "__main__":
    unittest.main()
