import unittest

from src.models.utils import average_ood_accuracy


class AverageOODAccuracyTest(unittest.TestCase):
    def test_wilds(self):
        for dataset in ('IWildCam', 'FMOW'):
            with self.subTest(dataset=dataset):
                scores = {
                    dataset + 'IDVal Accuracy': 0.90,
                    dataset + 'ID Accuracy': 0.85,
                    dataset + 'OOD Accuracy': 0.35,
                    dataset + 'OODacc_worst_region': 0.10,
                    dataset + 'OODF1-macro_all': 0.40,
                }
                self.assertEqual(average_ood_accuracy(scores), 0.35)

    def test_nonempty_split(self):
        scores = {'IWildCamIDNonEmpty Accuracy': 0.75,
                  'IWildCamOODNonEmpty Accuracy': 0.25}
        self.assertEqual(average_ood_accuracy(scores), 0.25)

    def test_imagenet(self):
        scores = {'epoch': 3, 'ImageNet Accuracy': 0.75,
                  'ImageNetV2 Accuracy': 0.625, 'ImageNetR Accuracy': 0.375}
        self.assertEqual(average_ood_accuracy(scores), 0.5)

    def test_no_ood_scores(self):
        self.assertEqual(average_ood_accuracy({}), 0)
        self.assertEqual(average_ood_accuracy({'FMOWID Accuracy': 0.8}), 0)


if __name__ == '__main__':
    unittest.main()
