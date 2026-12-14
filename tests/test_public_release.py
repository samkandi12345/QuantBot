import json
import unittest
from unittest.mock import patch

import main
import config.settings as settings
from scanner.stock_scanner import NIFTYINDICES_USER_AGENT, StockScanner


class PublicReleaseTests(unittest.TestCase):
    def test_streamlit_command_binds_to_ipv4_loopback(self):
        command = main._dashboard_command(8501)
        self.assertEqual(command[command.index("--server.address") + 1], "127.0.0.1")
        self.assertEqual(command[command.index("--server.port") + 1], "8501")

    def test_niftyindices_requests_use_the_app_user_agent(self):
        class Response:
            status = 200

            def __init__(self, body=b""):
                self.body = body

            def close(self):
                pass

            def geturl(self):
                return "https://www.niftyindices.com/Backpage.aspx/data"

            def read(self):
                return self.body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class Opener:
            def __init__(self):
                self.requests = []

            def open(self, request, timeout):
                self.requests.append(request)
                if request.data is None:
                    return Response()
                return Response(json.dumps({"d": [{
                    "Date": "01-Jan-2020", "TotalReturnsIndex": "100",
                }]}).encode())

        opener = Opener()
        with patch.object(settings, "DATA_CACHE_ENABLED", False), \
                patch("scanner.stock_scanner.urllib.request.build_opener",
                      return_value=opener):
            StockScanner().get_total_return_index_data()

        self.assertTrue(opener.requests)
        self.assertTrue(all(
            request.get_header("User-agent") == NIFTYINDICES_USER_AGENT
            for request in opener.requests))
        self.assertNotIn("Mozilla/", NIFTYINDICES_USER_AGENT)
        self.assertNotIn("Chrome/", NIFTYINDICES_USER_AGENT)


if __name__ == "__main__":
    unittest.main()
