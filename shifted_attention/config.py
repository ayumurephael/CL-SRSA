"""Serialized architecture and execution settings for CL-SRSA."""
from dataclasses import asdict, dataclass

ARCHITECTURE_ID = "dual-stream-cl-srsa-w256-v1"
SYSTEMS = ("F",)


@dataclass(frozen=True)
class ModelConfig:
    architecture_id: str = ARCHITECTURE_ID
    system: str = "F"
    patch_width: int = 8
    blocks: int = 8
    stream_width: int = 256
    temporal_heads: int = 8
    relation_heads: int = 8
    readout_heads: int = 8
    route_slots: int = 2
    route_dim: int = 32
    lag_radius: int = 8
    lag_head_tile: int = 1
    lag_receiver_tile: int = 8
    lag_donor_tile: int = 16
    root_seeds: int = 4
    point_seeds: int = 2
    aux_reconstruction: bool = True
    channel_chunk_size: int = 64
    source_chunk_size: int = 512
    time_chunk_size: int = 256
    patch_chunk_size: int = 64
    checkpoint_blocks: bool = True
    checkpoint_decoder: bool = False

    def __post_init__(self):
        if self.architecture_id != ARCHITECTURE_ID or self.system not in SYSTEMS:
            raise ValueError("Unrecognized architecture or comparison system")
        sizes = (self.patch_width, self.blocks, self.stream_width, self.temporal_heads,
                 self.relation_heads, self.readout_heads, self.route_slots, self.route_dim,
                 self.root_seeds, self.point_seeds, self.patch_chunk_size, self.time_chunk_size,
                 self.channel_chunk_size, self.source_chunk_size,
                 self.lag_head_tile, self.lag_receiver_tile, self.lag_donor_tile)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Model dimensions and tile sizes must be positive integers")
        if (self.stream_width % 2 or self.stream_width % self.temporal_heads
                or self.stream_width % self.relation_heads or self.final_width % self.readout_heads):
            raise ValueError("Incompatible feature and attention head dimensions")
        if type(self.lag_radius) is not int or self.lag_radius < 0:
            raise ValueError("Invalid readout lag-bias radius")

    @property
    def final_width(self):
        return 2 * self.stream_width

    @classmethod
    def for_system(cls, name, *, stream_width=None):
        """Production preset. Routing and matching use the same per-head width."""
        if name != "F" or (stream_width is not None and stream_width != 256):
            raise ValueError("Production CL-SRSA uses system F and two 256-wide streams")
        return cls()

    @classmethod
    def fixture(cls):
        return cls(stream_width=16, temporal_heads=2, relation_heads=2, readout_heads=2,
                   route_dim=8, blocks=1, patch_chunk_size=2)

    @classmethod
    def from_checkpoint(cls, config):
        if not isinstance(config, dict) or config.get("architecture_id") != ARCHITECTURE_ID:
            raise ValueError("Checkpoint must declare the CL-SRSA architecture")
        missing = asdict(cls()).keys() - config.keys()
        if missing:
            raise ValueError(f"Incomplete SRSA model_config: {sorted(missing)}")
        return cls(**config)
