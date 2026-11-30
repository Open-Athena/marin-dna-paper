"""Read pinned paper inputs from a local cache, optionally fetching missing files."""

import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import urlopen

import boto3
from botocore.config import Config


def verify(path, spec):
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Unexpected byte count for {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")


def download(spec, path):
    uri = spec["uri"]
    with TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / "download"
        if uri.startswith("https://"):
            with urlopen(uri, timeout=120) as response, target.open("wb") as out:
                shutil.copyfileobj(response, out)
        elif uri.startswith("s3://marin-us-east-02a/"):
            session = boto3.Session(profile_name=os.environ.get("CW_PROFILE", "coreweave"))
            client = session.client(
                "s3",
                endpoint_url="https://cwobject.com",
                region_name="US-EAST-02A",
                config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
            )
            obj = urlsplit(uri)
            with (
                client.get_object(Bucket=obj.netloc, Key=obj.path.lstrip("/"))["Body"] as body,
                target.open("wb") as out,
            ):
                shutil.copyfileobj(body, out, length=4 * 1024**2)
        else:
            obj = urlsplit(uri)
            boto3.client("s3", region_name="us-east-2").download_file(
                obj.netloc, obj.path.lstrip("/"), str(target)
            )
        verify(target, spec)
        target.replace(path)


def cached(path: Path, spec: dict, fetch: bool) -> Path:
    if not path.is_file():
        if not fetch:
            raise FileNotFoundError(f"Missing {path} ({spec['uri']}). Use --fetch to download it.")
        path.parent.mkdir(parents=True, exist_ok=True)
        download(spec, path)
    else:
        verify(path, spec)
    return path
