"""
The contract between the benchmark and a model.

A researcher writes one adapter per model. The adapter describes the model
according to its own published specs; the benchmark does everything else
(data, chip cutting, decoder, training, scoring).

What the benchmark gives the adapter
------------------------------------
forward() receives a float32 tensor of shape [B, T, C, H, W]:
    B  batch size
    T  number of dates (segmentation: 3; change detection: 1 per call)
    C  len(self.bands), in the order the adapter declared
    H  W  self.chip_size

The values are already normalized with the adapter's own mean and std.
Bands the model wants but the data does not have are filled according to
self.band_strategy. Bands the data has but the model does not want are
dropped.

What the adapter gives back
---------------------------
A list of feature maps, one per level, each [B, C_i, h_i, w_i], with
C_i == self.out_channels[i]. The shared decoder (UperNet) consumes them.
Four levels is typical for a ViT (outputs of evenly spaced blocks).

Bands available in the benchmark data (Sentinel-2 L2A, 10 m):
    B02, B03, B04, B8A, B11, B12
"""

DATA_BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]

BAND_STRATEGIES = {
    "subset":     "use only the bands both sides have; patch embedding sliced",
    "zero_fill":  "missing bands are fed as zeros (after normalization)",
    "mean_fill":  "missing bands are fed as the band's pretraining mean",
    "reinit":     "patch embedding re-initialized for the data's bands",
}

TEMPORAL_MODES = {
    "native":   "model takes all T dates at once",
    "per_date": "benchmark calls the encoder once per date and "
                "concatenates the features along channels",
}


class Adapter:
    # -- identity -----------------------------------------------------------
    name = None            # short id used on the command line, e.g. "terramind"
    source = None          # where the weights come from (URL, HF repo, registry)

    # -- inputs, from the model's own specs ---------------------------------
    bands = None           # band names the model expects, in its order
    mean = None            # per band, same order and units as the model expects
    std = None
    chip_size = None       # input height/width in pixels
    temporal = "per_date"  # one of TEMPORAL_MODES
    band_strategy = "zero_fill"  # one of BAND_STRATEGIES, used only on mismatch

    # -- outputs ------------------------------------------------------------
    out_channels = None    # channels of each returned feature level

    def build(self):
        """Create the encoder and load the pretrained weights.

        Return a torch.nn.Module. Called once.
        """
        raise NotImplementedError

    def forward(self, encoder, x):
        """Run the encoder. x is [B, T, C, H, W]; return a list of
        [B, C_i, h_i, w_i] feature maps (see module docstring)."""
        raise NotImplementedError

    # -- checked by `benchmark-gfm check` -----------------------------------
    def validate(self):
        missing = [k for k in ("name", "source", "bands", "mean", "std",
                               "chip_size", "out_channels")
                   if getattr(self, k) is None]
        if missing:
            raise ValueError("adapter {} is missing: {}".format(
                self.name, ", ".join(missing)))
        if not (len(self.bands) == len(self.mean) == len(self.std)):
            raise ValueError("bands, mean and std must have the same length")
        if self.temporal not in TEMPORAL_MODES:
            raise ValueError("temporal must be one of {}".format(list(TEMPORAL_MODES)))
        if self.band_strategy not in BAND_STRATEGIES:
            raise ValueError("band_strategy must be one of {}".format(list(BAND_STRATEGIES)))
