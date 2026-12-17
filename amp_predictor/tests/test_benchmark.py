import unittest
from pathlib import Path
import pandas as pd
import numpy as np
import amp_benchmark as amp

class BenchmarkTests(unittest.TestCase):
    def test_cleaning_and_test_priority(self):
        df = pd.DataFrame({
            "sequence":["ACDE","ACDE","FGHI","FGHI","LX","LMNP"],
            "label":[1,1,0,1,0,0],
            "split":["train","test","train","test","train","train"]
        })
        cleaned, audit = amp.clean(df)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(audit["invalid_rows_removed"],1)
        self.assertEqual(audit["conflicting_label_rows_removed"],2)
        self.assertEqual(audit["exact_cross_split_sequences"],1)
        self.assertEqual(cleaned.loc[cleaned.sequence=="ACDE","split"].item(),"test")
    def test_near_overlap_filter(self):
        train=pd.DataFrame({"sequence":["ACDEFGHIK","LLLLLLLL"]})
        test=pd.DataFrame({"sequence":["ACDEFGHIKL"]})
        filtered,n=amp.purge_similar_train(train,test)
        self.assertEqual(n,1)
        self.assertEqual(filtered.sequence.tolist(),["LLLLLLLL"])
    def test_composition(self):
        x=amp.features(["ACDEACDE"])
        self.assertEqual(x.shape,(1,21))
        self.assertEqual(x[0,0],8)
        self.assertAlmostEqual(np.sum(x[0,1:]),1)
    def test_metric_sanity(self):
        m=amp.metrics([0,1],[0,1],[0.1,0.9])
        self.assertEqual(m["auroc"],1.0)
        self.assertEqual(m["confusion_matrix"],[[1,0],[0,1]])
    def test_public_checksums(self):
        root=Path(__file__).resolve().parents[1]
        if not all((root/"data"/file).exists() for file in amp.FILES):
            self.skipTest("Optional public data not downloaded")
        df=amp.load_public(root/"data")
        self.assertEqual(len(df),8346)
        self.assertEqual(df.groupby(["split","label"]).size().to_dict(), {
            ("train",0):3338,("train",1):3338,("test",0):835,("test",1):835})

if __name__=="__main__":
    unittest.main()
