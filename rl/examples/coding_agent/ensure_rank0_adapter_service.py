"""Reconcile coding-agent routing without requiring brainpp in the GPU image."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen


def build_service(name: str, rjob_name: str, port: int, replica_index: str) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {
            "name": name,
            "labels": {"app.kubernetes.io/managed-by": "safactory"},
        },
        "spec": {
            "type": "ClusterIP",
            "selector": {
                "rjob.brainpp.cn/rjob-name": rjob_name,
                "rjob.brainpp.cn/rjob-task-type": "t0",
                "kubebrain.brainpp.cn/replica": replica_index,
            },
            "ports": [
                {"name": "gateway", "protocol": "TCP", "port": port, "targetPort": port}
            ],
        },
    }


def ensure_service(*, name: str, rjob_name: str, namespace: str, port: int,
                   replica_index: str = "0") -> str:
    endpoint = os.environ["KUBEBRAIN_CLUSTER_ENTRY"].rstrip("/")
    if urlsplit(endpoint).scheme not in {"http", "https"}:
        raise ValueError("KUBEBRAIN_CLUSTER_ENTRY must be an HTTP(S) endpoint")
    access_key = os.environ.get("BRAINPP_ACCESS_KEY_ID") or Path("/.auth/accesskey_id").read_text()
    secret_key = os.environ.get("BRAINPP_SECRET_ACCESS_KEY") or Path("/.auth/accesskey_secret").read_text()
    token = base64.b64encode(f"{access_key}:{secret_key}".encode()).decode()
    collection = f"{endpoint}/api/v1/namespaces/{quote(namespace, safe='')}/services"
    target = f"{collection}/{quote(name, safe='')}"

    def request(method: str, url: str, body: dict | None = None) -> None:
        headers = {"Authorization": f"Basic {token}", "Accept": "application/json"}
        data = None
        if body is not None:
            headers["Content-Type"] = (
                "application/merge-patch+json" if method == "PATCH" else "application/json"
            )
            data = json.dumps(body).encode()
        with urlopen(Request(url, data=data, headers=headers, method=method), timeout=30) as response:
            response.read()

    desired = build_service(name, rjob_name, port, replica_index)
    try:
        request("GET", target)
    except HTTPError as exc:
        if exc.code != 404:
            raise
        request("POST", collection, desired)
        return "created"
    # Preserve the allocated ClusterIP and any platform metadata.
    patch = {"metadata": {"labels": desired["metadata"]["labels"]},
             "spec": {"type": "ClusterIP",
                      "externalName": None,
                      "selector": desired["spec"]["selector"],
                      "ports": desired["spec"]["ports"]}}
    request("PATCH", target, patch)
    return "updated"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--rjob-name", required=True)
    parser.add_argument("--namespace", default="ailab-safeshared")
    parser.add_argument("--port", type=int, default=18001)
    parser.add_argument("--replica-index", default="0")
    args = parser.parse_args()
    action = ensure_service(name=args.name, rjob_name=args.rjob_name,
                            namespace=args.namespace, port=args.port,
                            replica_index=args.replica_index)
    print(f"Rank 0 adapter Service {action}: {args.name}.{args.namespace}.svc:{args.port}")


if __name__ == "__main__":
    main()
