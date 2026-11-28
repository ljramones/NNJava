"""Run in the pinned reference environment; Python/Torch remain verification-only."""
import unittest
import torch
from generate_gguf_fixture import project_q4


class QuantizedReferenceTest(unittest.TestCase):
    def test_column_chunking_preserves_skinny_and_tiled_accumulation_bits(self):
        torch.manual_seed(47)
        torch.set_num_threads(1)
        codes = torch.randint(-8, 8, (11, 35, 32)).float()
        scales = torch.randn(11, 35).half().float()
        for rows in (1, 16, 17, 32):
            values = torch.randn(1, rows, 35 * 32)
            full = project_q4(values, codes, scales, torch)
            chunked = project_q4(values, codes, scales, torch, max_terms=rows * 35 * 3)
            self.assertTrue(torch.equal(full.view(torch.int32), chunked.view(torch.int32)), rows)


if __name__ == '__main__':
    unittest.main()
