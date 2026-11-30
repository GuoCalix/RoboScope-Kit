"""Count successful, actual server forwards, not scheduler estimates."""
import importlib.util
import mmap
import struct
import sys
from pathlib import Path

source = Path(sys.argv.pop(1))
counts_path = Path(sys.argv.pop(1))
spec = importlib.util.spec_from_file_location("upstream_endpoint", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
shared = "--shared" in sys.argv
cls = module.SharedEndpoint if shared else module.RoboInFEndpoint
method = "get_actions" if shared else "get_action"
original = getattr(cls, method)
with counts_path.open("xb+") as stream:
    stream.truncate(16)
    counts = mmap.mmap(stream.fileno(), 16)


def counted(self, *args, **kwargs):
    size = len(args[0] if args else kwargs["episodes"]) if shared else 1
    result = original(self, *args, **kwargs)
    offset = 8 * (size - 1)
    struct.pack_into("<Q", counts, offset, struct.unpack_from("<Q", counts, offset)[0] + 1)
    return result


if __name__ == "__main__":
    setattr(cls, method, counted)
    module.main()
