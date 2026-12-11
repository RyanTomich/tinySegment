"""Spoken commands and their highlights in Heard history."""
import unittest

from tinysegment.demo.focus import Focus, extract_object


class FocusTests(unittest.TestCase):
    def test_command_fragments_preserve_the_exact_transcript(self):
        focus = Focus()
        for wake in ('Hey Bob', 'HI, BoB', 'Okay Bob', 'Bob'):
            with self.subTest(wake=wake):
                line = f'{wake}, help me find my Red Keys?!'
                self.assertEqual(focus.finish(line), 'Red Keys')
                entry = focus.snapshot()['transcripts'][-1]
                self.assertEqual(entry['text'], line)
                self.assertEqual(entry['fragments'], [
                    {'kind': 'wake', 'text': wake},
                    {'kind': 'plain', 'text': ', help me find my '},
                    {'kind': 'object', 'text': 'Red Keys'},
                    {'kind': 'plain', 'text': '?!'},
                ])

    def test_highlights_use_the_command_occurrence(self):
        focus = Focus()
        line = 'Keys? Hey Bob, find my Keys.'
        self.assertEqual(focus.finish(line), 'Keys')
        parts = focus.snapshot()['transcripts'][0]['fragments']
        self.assertEqual(''.join(part['text'] for part in parts), line)
        self.assertEqual(parts[0], {'kind': 'plain', 'text': 'Keys? '})
        self.assertEqual(parts[-2], {'kind': 'object', 'text': 'Keys'})

    def test_ignored_lines_stay_plain_and_keep_last_target(self):
        focus = Focus()
        focus.finish('Bob, person')
        for line in ('I told Bob to find my keys', 'Bobby, find my keys', "Bob's car", 'Hi Bob!',
                     'Okay Bob, find the', 'Bob, help me find', 'Okay Rob, person'):
            with self.subTest(line=line):
                self.assertIsNone(focus.finish(line))
                state = focus.snapshot()
                self.assertNotIn('fragments', state['transcripts'][-1])
                self.assertEqual(state['phrase'], 'person')

    def test_where_are_my_keys(self):
        self.assertEqual(extract_object('hey bob, where are my keys?'), 'keys')

    def test_help_me_find_my_keys(self):
        self.assertEqual(extract_object('hey Bob, help me find my keys'), 'keys')

    def test_unrelated_speech_does_not_change_the_target(self):
        self.assertIsNone(extract_object('the keys are on the table'))

    def test_clear_removes_finished_lines_and_keeps_the_object(self):
        focus = Focus()
        self.assertEqual(focus.finish('hey bob, where are my keys?'), 'keys')
        focus.clear_transcripts()
        state = focus.snapshot()
        self.assertEqual(state['transcripts'], [])
        self.assertEqual(state['heard'], '')
        self.assertEqual(state['phrase'], 'keys')
