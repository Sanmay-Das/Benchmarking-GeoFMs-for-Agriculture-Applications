"""Segmentation chips: download, read, normalize, map bands."""

import sys
import tarfile
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "configs"))
import paths as P  # noqa: E402
import registry as R  # noqa: E402

from adapters.base import DATA_BANDS  # noqa: E402

REPO_ID = "sanmay4119/geofm-agriculture-benchmark"
SOURCE_CHIPS = "prithvi"
SOURCE_SIZE = 224
DATES = 3
NODATA = -9999


def region_dir(region):
    return P.SEG_CHIPS / SOURCE_CHIPS / region


def fetch_region(region):
    dest = region_dir(region)
    if dest.is_dir() and any(dest.glob("*.mask.tif")):
        return dest
    from huggingface_hub import hf_hub_download
    remote = "segmentation/seg_{}_{}.tar".format(SOURCE_CHIPS, region)
    print("downloading", remote)
    tar = hf_hub_download(REPO_ID, remote, repo_type="dataset",
                          local_dir=str(P.DATA_ROOT / "_downloads"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar) as tf:
        tops = {n.split("/")[0] for n in tf.getnames()}
        if tops != {region}:
            raise SystemExit("{} holds {}, expected {}".format(remote, sorted(tops), region))
        tf.extractall(dest.parent)
    Path(tar).unlink()
    return dest


def list_chips(region):
    d = region_dir(region)
    names = sorted(P.chip_name(f.name[:-len(".mask.tif")])
                   for f in d.glob("*.mask.tif"))
    names = [n for n in names if n]
    if not names:
        raise SystemExit("no chips in {}".format(d))
    return names


def chip_coords(name):
    m = P.CHIP_NAME_RE.search(name)
    return int(m.group(1)), int(m.group(2))


def state_regions(state):
    r = R.cd_regions(state)
    return {"train": r["train"], "val": r["val"], "test": r["test"]}


class BandMapper:
    """Maps the data's 6 bands onto the adapter's declared bands."""

    def __init__(self, adapter):
        self.index, self.fill = [], []
        mean = adapter.mean or [0.0] * len(adapter.bands)
        for i, b in enumerate(adapter.bands):
            if b in DATA_BANDS:
                self.index.append(DATA_BANDS.index(b))
                self.fill.append(None)
            elif adapter.band_strategy == "zero_fill":
                self.index.append(None)
                self.fill.append(0.0)
            elif adapter.band_strategy == "mean_fill":
                self.index.append(None)
                self.fill.append(float(mean[i]))
            else:
                raise SystemExit(
                    "band {} is not in the data ({}); with band_strategy '{}' "
                    "declare only available bands".format(b, DATA_BANDS, adapter.band_strategy))
        self.mean = np.array(adapter.mean, dtype=np.float32).reshape(1, -1, 1, 1)
        self.std = np.array(adapter.std, dtype=np.float32).reshape(1, -1, 1, 1)

    def __call__(self, x):
        """x: raw [T, 6, H, W]. No-data pixels become 0 after normalization."""
        t, _, h, w = x.shape
        out = np.empty((t, len(self.index), h, w), dtype=np.float32)
        bad = np.zeros_like(out, dtype=bool)
        for j, (i, f) in enumerate(zip(self.index, self.fill)):
            if i is None:
                out[:, j] = f
            else:
                out[:, j] = x[:, i]
                bad[:, j] = x[:, i] == NODATA
        out = (out - self.mean) / self.std
        out[bad] = 0.0
        return out


class SegChips(Dataset):
    def __init__(self, region, adapter, train=False):
        if adapter.chip_size != SOURCE_SIZE:
            raise SystemExit("chip_size {} not supported yet; the published chips are {}"
                             .format(adapter.chip_size, SOURCE_SIZE))
        self.dir = region_dir(region)
        self.names = list_chips(region)
        self.bands = BandMapper(adapter)
        self.train = train

    def __len__(self):
        return len(self.names)

    def read(self, name):
        with rasterio.open(P.chip_image(self.dir, name)) as src:
            x = src.read().astype(np.float32)
        return x.reshape(DATES, len(DATA_BANDS), *x.shape[1:])

    def __getitem__(self, k):
        name = self.names[k]
        x = self.bands(self.read(name))
        with rasterio.open(str(self.dir / (name + ".mask.tif"))) as src:
            y = src.read(1).astype(np.int64) - 1
        y[(y < 0) | (y > 12)] = -1
        if self.train:
            if np.random.rand() < 0.5:
                x, y = x[..., ::-1], y[:, ::-1]
            if np.random.rand() < 0.5:
                x, y = x[..., ::-1, :], y[::-1, :]
            k90 = np.random.randint(4)
            x, y = np.rot90(x, k90, axes=(2, 3)), np.rot90(y, k90)
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())
