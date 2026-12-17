"""Exercise routing creation, reconciliation and API failures without a cluster."""

import json
import unittest
from urllib.error import HTTPError
from unittest.mock import MagicMock, patch

import ensure_rank0_adapter_service as service


class AdapterServiceTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(service.os.environ, {
            "KUBEBRAIN_CLUSTER_ENTRY": "https://cluster.example",
            "BRAINPP_ACCESS_KEY_ID": "test-access",
            "BRAINPP_SECRET_ACCESS_KEY": "test-secret",
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def ensure(self):
        return service.ensure_service(name="coding-adapter", rjob_name="coding-retry",
                                      namespace="training", port=18001, replica_index="2")

    @patch.object(service, "urlopen")
    def test_update_routes_to_actual_replica_and_preserves_cluster_ip(self, opener):
        opener.return_value = MagicMock()
        self.assertEqual(self.ensure(), "updated")
        request = opener.call_args_list[1].args[0]
        body = json.loads(request.data)
        self.assertEqual(request.method, "PATCH")
        self.assertEqual(request.get_header("Content-type"), "application/merge-patch+json")
        self.assertEqual(body["spec"]["selector"], {
            "rjob.brainpp.cn/rjob-name": "coding-retry",
            "rjob.brainpp.cn/rjob-task-type": "t0",
            "kubebrain.brainpp.cn/replica": "2",
        })
        self.assertNotIn("clusterIP", body["spec"])

    @patch.object(service, "urlopen")
    def test_missing_service_is_created(self, opener):
        opener.side_effect = [HTTPError("url", 404, "missing", {}, None), MagicMock()]
        self.assertEqual(self.ensure(), "created")
        request = opener.call_args_list[1].args[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.full_url, "https://cluster.example/api/v1/namespaces/training/services")
        self.assertEqual(json.loads(request.data)["spec"]["ports"][0]["targetPort"], 18001)

    @patch.object(service, "urlopen")
    def test_forbidden_is_not_treated_as_missing(self, opener):
        opener.side_effect = HTTPError("url", 403, "forbidden", {}, None)
        with self.assertRaises(HTTPError):
            self.ensure()
        self.assertEqual(opener.call_count, 1)


if __name__ == "__main__":
    unittest.main()
