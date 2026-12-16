"""Read and write files that live either on local disk or in S3.

S3 credentials come from the usual AWS chain (env vars, ~/.aws, IAM role).
Set AWS_ENDPOINT_URL to use an S3-compatible store (MinIO, LocalStack).
"""

import io
import os
from pathlib import Path

import pandas as pd

TABLE_SUFFIXES = (".parquet", ".csv")


def is_s3(uri):
    return str(uri).startswith("s3://")


def split_s3(uri):
    bucket, _, key = str(uri)[5:].partition("/")
    return bucket, key


def join(root, *parts):
    root = str(root).rstrip("/")
    return "/".join([root, *[p.strip("/") for p in parts]]) if is_s3(root) else str(Path(root, *parts))


def _client():
    import boto3
    return boto3.client("s3", endpoint_url=os.environ.get("AWS_ENDPOINT_URL") or None)


def list_files(prefix, suffixes=TABLE_SUFFIXES):
    """All files under a folder / S3 prefix with one of the given suffixes, sorted."""
    if is_s3(prefix):
        bucket, key = split_s3(prefix)
        key = key.rstrip("/") + "/" if key else ""
        out = []
        for page in _client().get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=key):
            out += [f"s3://{bucket}/{o['Key']}" for o in page.get("Contents", [])
                    if o["Key"].endswith(suffixes)]
        return sorted(out)
    p = Path(prefix)
    return sorted(str(f) for f in p.rglob("*") if f.suffix in suffixes) if p.exists() else []


def read_bytes(uri):
    if is_s3(uri):
        bucket, key = split_s3(uri)
        return _client().get_object(Bucket=bucket, Key=key)["Body"].read()
    return Path(uri).read_bytes()


def write_bytes(uri, data):
    if is_s3(uri):
        bucket, key = split_s3(uri)
        _client().put_object(Bucket=bucket, Key=key, Body=data)
    else:
        Path(uri).parent.mkdir(parents=True, exist_ok=True)
        Path(uri).write_bytes(data)


def read_table(prefix, required=True):
    """Concatenate every .parquet / .csv file under a prefix into one DataFrame."""
    files = list_files(prefix)
    if not files:
        if required:
            raise FileNotFoundError(f"No .parquet or .csv files found under {prefix}")
        return None
    frames = []
    for f in files:
        buf = io.BytesIO(read_bytes(f))
        frames.append(pd.read_parquet(buf) if f.endswith(".parquet") else pd.read_csv(buf))
    return pd.concat(frames, ignore_index=True)


def write_table(df, uri):
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    write_bytes(uri, buf.getvalue())


def upload_dir(local_dir, s3_uri):
    """Copy a local folder (recursively) to an S3 prefix. Returns the number of files."""
    local_dir = Path(local_dir)
    n = 0
    for f in sorted(local_dir.rglob("*")):
        if f.is_file():
            write_bytes(join(s3_uri, f.relative_to(local_dir).as_posix()), f.read_bytes())
            n += 1
    return n
