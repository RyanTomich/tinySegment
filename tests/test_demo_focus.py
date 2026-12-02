"""Demo tests for hey-Bob object extraction."""
import unittest

from tinysegment.demo.focus import extract_object


class FocusTests(unittest.TestCase):
    def test_where_are_my_keys(self):
        self.assertEqual(extract_object('hey bob, where are my keys?'), 'keys')

    def test_help_me_find_my_keys(self):
        self.assertEqual(extract_object('hey Bob, help me find my keys'), 'keys')

    def test_unrelated_speech_does_not_change_the_target(self):
        self.assertIsNone(extract_object('the keys are on the table'))

    def test_clear_removes_finished_lines_and_keeps_the_object(self):
        from tinysegment.demo.focus import Focus
        focus = Focus()
        self.assertEqual(focus.finish('hey bob, where are my keys?'), 'keys')
        focus.clear_transcripts()
        state = focus.snapshot()
        self.assertEqual(state['transcripts'], [])
        self.assertEqual(state['heard'], '')
        self.assertEqual(state['phrase'], 'keys')
