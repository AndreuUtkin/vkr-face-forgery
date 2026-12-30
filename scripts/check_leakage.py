"""Квантификация утечки train<->test по md5 содержимого изображений."""
import glob, hashlib, os, io
import pandas as pd
def hashes(pattern):
    s=set()
    for pf in sorted(glob.glob(pattern)):
        df=pd.read_parquet(pf, columns=["image"])
        for img in df["image"]:
            b=img["bytes"] if isinstance(img,dict) else img
            s.add(hashlib.md5(b).hexdigest())
    return s
tr=hashes(".hf_cache/raju/data/train-*.parquet")
te=hashes(".hf_cache/raju/data/test-*.parquet")
print(f"train uniq hashes: {len(tr)}")
print(f"test  uniq hashes: {len(te)}")
inter=tr&te
print(f"ПЕРЕСЕЧЕНИЕ train∩test: {len(inter)}  ({100*len(inter)/max(len(te),1):.1f}% теста)")
print(f"test, которых НЕТ в train: {len(te-tr)}")
