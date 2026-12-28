"""Static GPU gather/scatter for the native bridge. Each warp copies up to 128 bytes."""

import numpy as np
import warp as wp


@wp.func_native("""
  unsigned char* dst = reinterpret_cast<unsigned char*>(dst_address);
  const unsigned char* src = reinterpret_cast<const unsigned char*>(src_address);
  int i = lane * 4;
  if (i + 4 <= count && ((dst_address | src_address) & 3) == 0) {
    reinterpret_cast<unsigned int*>(dst)[lane] = reinterpret_cast<const unsigned int*>(src)[lane];
  } else {
    for (int j = i; j < i + 4 && j < count; ++j) dst[j] = src[j];
  }
""")
def copy_lane(dst_address: wp.uint64, src_address: wp.uint64, count: int, lane: int):
  ...


@wp.kernel(enable_backward=False)
def copy_tiles(dst: wp.array(dtype=wp.uint64), src: wp.array(dtype=wp.uint64), lengths: wp.array(dtype=int)):
  t = wp.tid()
  tile = t // 32
  copy_lane(dst[tile], src[tile], lengths[tile], t % 32)


class Tiles:
  """The solver and packet own the arrays. Both source and destination addresses are fixed over graph replay."""

  def __init__(self, packed, parts):
    self.device = packed.device
    rows = []
    for _, raw, offset, *_ in parts:
      if raw.device != self.device or offset < 0 or offset + raw.size > packed.size:
        raise ValueError("Native gather/scatter exceeds packet capacity or crosses devices")
      for start in range(0, raw.size, 128):
        rows.append((packed.ptr + offset + start, raw.ptr + start, min(128, raw.size - start)))
    target, source, counts = zip(*rows, strict=True)
    self.packet = wp.array(np.asarray(target, np.uint64), dtype=wp.uint64, device=self.device)
    self.fields = wp.array(np.asarray(source, np.uint64), dtype=wp.uint64, device=self.device)
    self.counts = wp.array(np.asarray(counts, np.int32), dtype=wp.int32, device=self.device)
    wp.load_module(module=copy_tiles.module, device=self.device)

  def launch(self, gather):
    dst, src = (self.packet, self.fields) if gather else (self.fields, self.packet)
    wp.launch(copy_tiles, dim=32 * self.counts.size, inputs=[dst, src, self.counts], device=self.device)
