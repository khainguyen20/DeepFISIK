"""Classification splits keep crops of one simulation together."""
from pathlib import Path
import json
from types import SimpleNamespace
import tempfile
import unittest
import warnings

from deepfisik.original.dataset import OligomerDataset
from deepfisik.original.graphs import GraphConfig
from deepfisik.original.cli import make_splits


class CropSplits(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.sources = []
        for c in range(4):
            root = self.base / str(c)
            self.sources.append(dict(root=root, class_index=c))
            (root / 'raw').mkdir(parents=True)
            (root / 'processed').mkdir()
            # Identical parent numbers in separate classes, noncontiguous movie IDs.
            lines = []
            for i in range(60):
                movie = 3*i + 1
                (root/'processed'/f'data_{movie}.pt').touch()
                (root/'raw'/f'graph_{movie}.csv').touch()
                lines.append(f'{movie},{i//3}\n')
            (root/'simulation_id_mapping.csv').write_text('movie_id,source_id\n'+''.join(reversed(lines)))
        self.args = SimpleNamespace(group_csv=None, splits=None, legacy_splits=None, split_seed=50, limit=50)

    def dataset(self, processed=True):
        return OligomerDataset(self.sources,GraphConfig(),processed=processed,limit=50,file_order='seed42')

    def test_grouping(self):
        for processed in (True,False):
            dataset = self.dataset(processed)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',UserWarning)
                m = make_splits(self.args,dataset)
            seen = {}
            for name, ids in m['splits'].items():
                classes = set()
                for i in ids:
                    path,label,_ = dataset.records[i]
                    classes.add(label)
                    key = (label,(int(path.stem.split('_')[1])-1)//9)
                    self.assertEqual(name,seen.setdefault(key,name))
                self.assertEqual(classes,set(range(4)))
            self.assertLess(len(seen),len(dataset))
            self.assertEqual(len(seen),len(set(m['groups'])))

    def test_incomplete_and_duplicate_mapping(self):
        path = self.base/'0'/'simulation_id_mapping.csv'
        path.write_text('movie_id,source_id\n1,0\n')
        with self.assertRaisesRegex(ValueError,'Missing source'):
            make_splits(self.args,self.dataset())
        path.write_text('movie_id,source_id\n1,0\n1,1\n')
        with self.assertRaisesRegex(ValueError,'duplicate movie'):
            make_splits(self.args,self.dataset())
        path.unlink()
        with self.assertRaisesRegex(ValueError,'Missing simulation mapping'):
            make_splits(self.args,self.dataset())

    def test_explicit_and_saved_groups_cannot_separate_siblings(self):
        dataset = self.dataset()
        m = make_splits(self.args,dataset)
        groups = [str(i) for i in range(len(dataset))]
        self.args.group_csv = self.base/'bad.csv'
        self.args.group_csv.write_text('dataset_index,group_id\n'+''.join(f'{g},{g}\n' for g in groups))
        with self.assertRaisesRegex(ValueError,'separate crops'):
            make_splits(self.args,dataset)
        self.args.group_csv = None
        self.args.splits = self.base/'saved.json'
        self.args.splits.write_text(json.dumps(m))
        self.assertEqual(m['splits'],make_splits(self.args,dataset)['splits'])
        m['groups'] = groups
        self.args.splits.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'separate crops'):
            make_splits(self.args,dataset)


if __name__ == '__main__':
    unittest.main()
