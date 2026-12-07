import io
import unittest
from unittest.mock import call, patch
from urllib.error import HTTPError, URLError

from replica_pipeline import h3_submit


class H3RequestTests(unittest.TestCase):
    def setUp(self):
        urlopen = patch.object(h3_submit.urllib.request, "urlopen")
        sleep = patch.object(h3_submit.time, "sleep")
        self.urlopen = urlopen.start()
        self.sleep = sleep.start()
        self.addCleanup(urlopen.stop)
        self.addCleanup(sleep.stop)

    def test_two_timeouts_then_returns_body(self):
        self.urlopen.side_effect = [TimeoutError(), TimeoutError(), io.BytesIO(b"result")]

        self.assertEqual(h3_submit.req("fake", "/v1/videos"), b"result")
        self.assertEqual(self.urlopen.call_count, 3)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])

    def test_fourth_timeout_raises(self):
        last_error = TimeoutError("fourth request")
        self.urlopen.side_effect = [TimeoutError(), TimeoutError(), TimeoutError(), last_error]

        with self.assertRaises(TimeoutError) as caught:
            h3_submit.req("fake", "/v1/videos")

        self.assertIs(caught.exception, last_error)
        self.assertEqual(self.urlopen.call_count, 4)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2), call(4)])

    def test_http_400_raises_without_retry(self):
        error = HTTPError("http://example.test", 400, "Bad Request", {}, io.BytesIO(b"bad input"))
        self.urlopen.side_effect = error

        with self.assertRaises(HTTPError) as caught:
            h3_submit.req("fake", "/v1/videos")

        self.assertIs(caught.exception, error)
        self.assertEqual(caught.exception.read(), b"bad input")
        self.urlopen.assert_called_once()
        self.sleep.assert_not_called()

    def test_retries_rate_limit_server_error_and_wrapped_connection_error(self):
        self.urlopen.side_effect = [
            HTTPError("http://example.test", 429, "Too Many Requests", {}, io.BytesIO()),
            HTTPError("http://example.test", 503, "Service Unavailable", {}, io.BytesIO()),
            URLError(ConnectionResetError()),
            io.BytesIO(b"result"),
        ]

        self.assertEqual(h3_submit.req("fake", "/v1/videos"), b"result")
        self.assertEqual(self.urlopen.call_count, 4)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2), call(4)])

    def test_unrelated_url_error_raises_without_retry(self):
        self.urlopen.side_effect = URLError("unknown URL type")

        with self.assertRaises(URLError):
            h3_submit.req("fake", "/v1/videos")

        self.urlopen.assert_called_once()
        self.sleep.assert_not_called()
