"""Read original certificate bytes on demand; no change to spectral kernels."""
import json
from collections import OrderedDict
from pathlib import Path
from zipfile import ZipFile


def build_index(directory, manifest):
    directory = Path(directory)
    paths = sorted(p for p in directory.glob('*.zip')
                   if p.name.startswith(('certificates_', 'residual_')))
    if (directory / 'certificates_008(1).zip') in paths:
        paths = [p for p in paths if p.name != 'certificates_008.zip']
    index = {}
    for path in paths:
        with ZipFile(path) as archive:
            for item in archive.infolist():
                if item.is_dir():
                    continue
                relative = (item.filename if item.filename.startswith('data/')
                            else 'data/residual/all_orders_json/' + item.filename)
                assert relative in manifest, relative
                assert relative not in index, relative
                index[relative] = [path.name, item.filename]
    # Current packages include every certificate. Older distributions may
    # keep an individual residual JSON beside the ZIPs; accept either layout.
    for path in sorted(directory.glob('n_*.json')):
        relative = 'data/residual/all_orders_json/' + path.name
        assert relative in manifest, relative
        if relative not in index:
            index[relative] = [path.name, None]
    expected = {p for p in manifest if '/all_orders_json/' in p}
    assert set(index) == expected, (len(index), len(expected))
    return index


class ArchiveSource:
    def __init__(self, directory, index_file):
        self.directory = Path(directory)
        self.index = json.loads(Path(index_file).read_text())
        self.archives = OrderedDict()

    def read(self, relative):
        filename, member = self.index[relative]
        if member is None:
            return (self.directory / filename).read_bytes()
        if filename in self.archives:
            archive = self.archives.pop(filename)
        else:
            while len(self.archives) >= 2:
                _, old = self.archives.popitem(last=False)
                old.close()
            archive = ZipFile(self.directory / filename)
        self.archives[filename] = archive
        return archive.read(member)
