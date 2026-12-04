"""Manual artifact checks with fixture text; no LLM downloads or GPU execution.

Run: python -m unittest discover -s tests -p test_llm_generation.py -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from src.llm_generate import save_response_artifacts
from src.methods.llm_init import load_proposal, proportional_proposal, proposal_digest


class GenerationArtifactTests(unittest.TestCase):
    def test_valid_output_produces_the_same_reusable_weights(self):
        fixture = proportional_proposal()
        response = json.dumps(fixture)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            digest = save_response_artifacts(
                path, response + '<|im_end|>', response, [10, 20],
                ended_with_eos=True, hit_limit=False,
            )
            self.assertEqual(digest, proposal_digest(fixture))
            self.assertEqual(proposal_digest(load_proposal(path / 'proposal.json')), digest)
            self.assertEqual((path / 'raw_response.txt').read_text(), response + '<|im_end|>')
            self.assertEqual(json.loads((path / 'output_token_ids.json').read_text()), [10, 20])
            with self.assertRaises(FileExistsError):
                save_response_artifacts(
                    path, 'replacement', 'replacement', [], ended_with_eos=True, hit_limit=False,
                )
            self.assertEqual((path / 'response.txt').read_text(), response)

    def test_invalid_response_is_preserved_without_a_fallback_proposal(self):
        response = 'Here is some Python instead of weights: print(1)'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaises(ValueError):
                save_response_artifacts(
                    path, response, response, [10], ended_with_eos=True, hit_limit=False,
                )
            self.assertEqual((path / 'response.txt').read_text(), response)
            self.assertFalse((path / 'proposal.json').exists())

    def test_budget_limit_rejects_output_even_if_it_contains_valid_json(self):
        response = json.dumps(proportional_proposal())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaisesRegex(ValueError, 'limit'):
                save_response_artifacts(
                    path, response, response, [10], ended_with_eos=False, hit_limit=True,
                )
            self.assertEqual((path / 'response.txt').read_text(), response)
            self.assertFalse((path / 'proposal.json').exists())

    def test_missing_eos_rejects_valid_json_even_before_a_budget_limit(self):
        response = json.dumps(proportional_proposal())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaisesRegex(ValueError, 'EOS'):
                save_response_artifacts(
                    path, response, response, [10], ended_with_eos=False, hit_limit=False,
                )
            self.assertEqual((path / 'response.txt').read_text(), response)
            self.assertFalse((path / 'proposal.json').exists())


if __name__ == '__main__':
    unittest.main()
