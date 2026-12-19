import itertools,unittest
from partition_guard import partition
class Test(unittest.TestCase):
    def test_partition_complete(self):
        for ids in itertools.product(range(4),repeat=4):
            for e in itertools.product((0,1),repeat=4):
                q=partition(ids,range(4),e,[1]*4)
                self.assertEqual(sorted(x[0] for g in q for x in g),[i for i in range(4) if e[i]])
                for j,g in enumerate(q):
                    self.assertTrue(all(ids[int(i)]%2==j for i,_ in g))
