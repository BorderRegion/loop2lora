"""Pin and download eight new PG-19 test books from DeepMind's public bucket."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
from urllib.parse import quote,urlencode
from urllib.request import urlopen


API = "https://storage.googleapis.com/storage/v1/b/deepmind-gutenberg/o"


def main(args):
    args.texts.mkdir(parents=True,exist_ok=True)
    if args.manifest.exists():
        panel = json.loads(args.manifest.read_text())["books"]
    else:
        used = {r["metadata"]["id"] for r in map(json.loads,args.previous.read_text().splitlines())
                if r.get("kind")=="document" and r.get("corpus")=="pg19"}
        if len(used)!=8:
            raise ValueError("incomplete exclusion panel")
        for panel_path in args.exclude_panel:
            used.update(int(Path(r["name"]).stem) for r in json.loads(panel_path.read_text())["books"])
        query = urlencode(dict(prefix="test/",fields="items(name,generation,size,md5Hash),nextPageToken",maxResults=200))
        with urlopen(API+"?"+query,timeout=30) as response:
            listing = json.load(response)
        if "nextPageToken" in listing or len(listing["items"])!=100:
            raise ValueError("incomplete official test listing")
        eligible = sorted((r for r in listing["items"] if int(Path(r["name"]).stem) not in used
                           and int(r["size"])>=args.min_bytes),key=lambda r:r["name"])
        panel = random.Random(args.seed).sample(eligible,args.count)

    def fetch(record):
        path = args.texts/Path(record["name"]).name
        if path.exists():
            data = path.read_bytes()
        else:
            url = API+"/"+quote(record["name"],safe="")+"?"+urlencode(dict(alt="media",generation=record["generation"]))
            with urlopen(url,timeout=40) as response:
                data = response.read()
        md5 = base64.b64encode(hashlib.md5(data).digest()).decode()
        sha = hashlib.sha256(data).hexdigest()
        if len(data)!=int(record["size"]) or md5!=record["md5Hash"] or record.get("sha256",sha)!=sha:
            raise ValueError(f"book integrity failed for {path.name}")
        if not path.exists():
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
        return dict(**{k:v for k,v in record.items() if k!="sha256"},sha256=sha)

    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = list(pool.map(fetch,panel))
    data = dict(source="google-deepmind/pg19 public test",bucket="deepmind-gutenberg",seed=args.seed,books=verified)
    if args.manifest.exists() and data!=json.loads(args.manifest.read_text()):
        raise ValueError("existing book panel changed")
    args.manifest.parent.mkdir(exist_ok=True,parents=True)
    args.manifest.write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("previous","texts","manifest"):
        p.add_argument(name,type=Path)
    p.add_argument("--exclude-panel",type=Path,action="append",default=[])
    p.add_argument("--min-bytes",type=int,default=0)
    p.add_argument("--seed",type=int,default=63411)
    p.add_argument("--count",type=int,default=8)
    main(p.parse_args())
