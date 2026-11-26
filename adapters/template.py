"""
Adapter template.

    cp adapters/template.py adapters/<yourmodel>.py

Rename the class and the ADAPTER line at the bottom, then fill in every TODO
from your model's own documentation (paper, model card, repo). Band order
and normalization values are often only in the model's source code.

Then run:
    ./benchmark-gfm check --model <yourmodel>
"""

from adapters.base import Adapter


class MyModel(Adapter):
    name = "mymodel"                     # TODO: short id
    source = "TODO"                      # TODO: HF repo, URL or registry name

    bands = ["TODO"]                     # TODO: Sentinel-2 IDs, e.g. ["B02", "B03", "B8A"]
                                         #       (not BLUE/NIR; see S2_BANDS in base.py)
    norm_source = "train_region"         # or "pretraining" (then fill mean and std)
    mean = None                          # pretraining mean per band, same order as bands
    std = None                           # pretraining std per band, same order as bands
    chip_size = 224                      # TODO: model input size
    temporal = "per_date"                # TODO: "native" or "per_date"
    band_strategy = "mean_fill"          # "subset" if your model supports it; see base.py

    out_channels = [768, 768, 768, 768]  # TODO: channels per feature level

    # Optional: your model's own training settings. Leave out any key to use
    # the benchmark default (DEFAULT_RECIPE in base.py).
    recipe = {
        # "decoder": "unet",               # one of DECODERS in base.py
        # "lr": 2e-5,
        # "epochs": 100,
        # "batch_size": 8,
    }

    recipe_cd = None                     # optional: keys that differ for change detection

    requires = []                        # TODO: extra packages, e.g. ["terratorch>=1.2.5"]

    def build(self):
        # TODO: construct the encoder and load pretrained weights.
        raise NotImplementedError

    def forward(self, encoder, x):
        # x: [B, T, C, H, W], already normalized.
        # TODO: return a list of [B, C_i, h_i, w_i] feature maps.
        raise NotImplementedError


ADAPTER = MyModel
